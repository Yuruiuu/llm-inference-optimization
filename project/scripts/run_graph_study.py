"""Compare the native vLLM capture list and a sparser list on one GPU."""

import argparse
import datetime
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads((ROOT / "configs/baseline.json").read_text())
URL = f"http://{BASELINE['host']}:{BASELINE['port']}"
DEFAULT = [1, 2, 4, *range(8, 513, 8)]
COMPACT = [1, 2, 4, 8, 16, 24, 32, 64, 96, 128, 192, 256, 320, 384, 448, 512]
ENV = {
    "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_OFFLINE": "1", "HF_HOME": str(ROOT / "cache/huggingface"),
    "VLLM_CACHE_ROOT": str(ROOT / "cache/vllm"),
    "TORCHINDUCTOR_CACHE_DIR": str(ROOT / "cache/torchinductor"),
    "TRITON_CACHE_DIR": str(ROOT / "cache/triton"),
    "DO_NOT_TRACK": "1", "VLLM_NO_USAGE_STATS": "1",
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def endpoint(path, method="GET", timeout=5, data=None):
    request = Request(URL + path, method=method, data=None if data is None else json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def wait_ready(proc):
    for _ in range(1800):
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with {proc.returncode}")
        try:
            endpoint("/health", timeout=2)
            return
        except (OSError, URLError):
            time.sleep(1)
    raise TimeoutError("Baseline endpoint did not become healthy")


def stop(proc):
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=15)


def warmup(out):
    rows = [json.loads(line) for line in (ROOT / "data/qa/requests.jsonl").read_text().splitlines()]
    for kind in ("short", "long"):
        row = next(row for row in rows if row["split"] == "calibration" and row["kind"] == kind)
        value = endpoint("/v1/chat/completions", method="POST", timeout=45, data={
            "model": BASELINE["served_model_name"], "messages": row["messages"], "max_tokens": 16, "temperature": 0,
        })
        assert json.loads(value)["choices"][0]["message"]["content"]
        (out / f"warmup-{kind}.json").write_bytes(value)


def get_startup(out, seconds, pid, expected):
    log = (out / "server.log").read_text(errors="replace")
    config_line = next(line for line in log.splitlines() if "Initializing a V1 LLM engine" in line)
    config = json.JSONDecoder().raw_decode(config_line.split("compilation_config=", 1)[1])[0]
    sizes = config["cudagraph_capture_sizes"]
    if sorted(sizes) != expected or not config["use_cudagraph"]:
        raise RuntimeError(f"Unexpected effective graph sizes: {sizes}")
    captured = re.search(r"Graph capturing finished in (\d+) secs, took ([\d.]+) GiB", log)
    if not captured:
        raise RuntimeError("Missing capture metrics")
    kv_tokens = int(re.search(r"GPU KV cache size: ([\d,]+)", log)[1].replace(",", ""))
    child_output = subprocess.run(["ps", "-o", "pid=", "--ppid", str(pid)], text=True, capture_output=True)
    project_pids = {pid, *(int(line) for line in child_output.stdout.split())}
    gpu = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                   "--format=csv,noheader,nounits"], text=True)
    memory = sum(int(mem) for entry in gpu.splitlines() if "," in entry
                 for child, mem in [entry.split(",")] if int(child) in project_pids)
    return {
        "ready_s": round(seconds, 3), "capture_s": int(captured[1]), "capture_gib": float(captured[2]),
        "project_gpu_mib_after_ready": memory, "kv_tokens": kv_tokens, "compilation_config": config,
        "readiness_check_interval_s": 1,
    }


def replay(out, scenario, rep, trace, tag):
    subprocess.run([
        sys.executable, "scripts/replay_qa.py", "--scenario", scenario, "--rep", str(rep),
        "--trace", str(trace), "--retag", "--cache-namespace", tag, "--output", str(out), "--base-url", URL,
    ], check=True)
    summary = json.loads((out / "summary.json").read_text())
    if summary["groups"]["all"]["success"] != summary["groups"]["all"]["n"]:
        raise RuntimeError(f"Incomplete replay: {out}")


def boot(out, variant, rep, scenarios, trace_profile=False):
    out.mkdir(parents=True)
    config = dict(BASELINE)
    expected = DEFAULT
    if variant == "compact":
        expected = COMPACT
        config["compilation_config"] = json.dumps({"cudagraph_capture_sizes": COMPACT})
    command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
    for key, value in config.items():
        command.extend(["--" + key.replace("_", "-"), str(ROOT / value if key == "model" else value)])
    profile_dir = out / "traces"
    profile_dir.mkdir()
    env = dict(os.environ, **ENV)
    if trace_profile:
        env["VLLM_TORCH_PROFILER_DIR"] = str(profile_dir)
    else:
        env.pop("VLLM_TORCH_PROFILER_DIR", None)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((BASELINE["host"], BASELINE["port"]))
    write_json(out / "launch.json", {"command": command, "profile_enabled": trace_profile,
                                    "date": datetime.datetime.now().astimezone().isoformat()})
    started = time.monotonic()
    with (out / "server.log").open("w") as log:
        proc = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_ready(proc)
        seconds = time.monotonic() - started
        write_json(out / "startup.json", get_startup(out, seconds, proc.pid, expected))
        warmup(out)
        for scenario in scenarios:
            trace = ROOT / f"results/qa-baseline/r{rep}-{scenario}/trace.json"
            replay(out / scenario, scenario, rep, trace, str(out / scenario))
        if trace_profile:
            try:
                collect_profile(out)
            except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
                write_json(out / "profile-error.json", {"error": str(error)})
                print(f"Profiler failed for {out.name}: {error}", flush=True)
    finally:
        stop(proc)


def collect_profile(out):
    profile_dir = out / "traces"
    trace = json.loads((ROOT / "results/qa-baseline/r1-burst/trace.json").read_text())
    subset = [dict(event, arrival_s=round(event["arrival_s"] - 2.9, 5))
              for event in trace if 2.9 <= event["arrival_s"] < 4.7]
    path = out / "profile-trace.json"
    write_json(path, subset)
    endpoint("/start_profile", "POST", timeout=25)
    try:
        replay(out/"profile-sample", "burst", 1, path, str(out/"profile"))
    finally:
        endpoint("/stop_profile", "POST", timeout=90)
    if not list(profile_dir.glob("*.pt.trace.json.gz")):
        raise RuntimeError("Profiler produced no trace")



def restore():
    subprocess.run([sys.executable, "scripts/service.py", "start"], check=True, env=dict(os.environ, **ENV))
    pid = int((ROOT / "logs/server.pid").read_text())
    for _ in range(1800):
        try:
            endpoint("/health", timeout=2)
            return pid
        except (OSError, URLError):
            time.sleep(1)
    raise TimeoutError("Restored baseline did not become healthy")


def main(out, recover_stopped=False, scenarios_by_rep=None, profile=True, resume=False):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=resume)
    metrics = "" if recover_stopped else endpoint("/metrics").decode()
    assert not any(float(line.rsplit(" ", 1)[1]) for line in metrics.splitlines()
                   if line.startswith(("vllm:num_requests_running{", "vllm:num_requests_waiting{")))
    startup_manifest = ROOT / "environment/launch.json"
    if not resume or not (out / "original-launch.json").exists():
        (out / "original-launch.json").write_bytes(startup_manifest.read_bytes())
    original_pid = int((ROOT / "logs/server.pid").read_text())
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    if not recover_stopped:
        subprocess.run([sys.executable, "scripts/service.py", "stop"], check=True)
    try:
        for _ in range(35):
            state = Path(f"/proc/{original_pid}/status")
            if not state.exists() or "\nState:\tZ" in state.read_text():
                break
            time.sleep(1)
        else:
            raise TimeoutError("Original project service did not stop")
        for variant, rep in (("default", 1), ("compact", 1), ("compact", 2), ("default", 2)):
            run_path = out / f"r{rep}-{variant}"
            if resume and run_path.exists():
                if all((run_path / "burst" / route / "summary.json").is_file() for route in ("direct", "gateway")):
                    continue
                raise RuntimeError(f"Archive partial output before restarting: {run_path}")
            if scenarios_by_rep:
                scenes = scenarios_by_rep[rep]
            else:
                scenes = ("short", "mixed", "burst") if rep == 1 else ("burst", "mixed", "short")
            boot(run_path, variant, rep, scenes, trace_profile=(profile and rep == 2))
    finally:
        if not Path(f"/proc/{original_pid}/cmdline").exists() or not Path(f"/proc/{original_pid}/cmdline").read_bytes():
            pid = restore()
            warmup(out)
            print(f"Default baseline restored, PID {pid}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recover-stopped", action="store_true", help="Continue after the original baseline has stopped")
    parser.add_argument("--isolated-port", type=int, help="Run on a separate port and leave the primary service active")
    args = parser.parse_args()
    if args.isolated_port is None:
        main(args.output, args.recover_stopped)
    else:
        primary_metrics = endpoint("/metrics").decode()
        primary_counters = tuple(sorted(line for line in primary_metrics.splitlines()
                                        if line.startswith("vllm:request_success_total{")))
        available = int(subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).splitlines()[0])
        if available < 40000:
            raise RuntimeError(f"Only {available} MiB free for the isolated experiment")
        primary_url = URL
        BASELINE["port"] = args.isolated_port
        URL = f"http://{BASELINE['host']}:{BASELINE['port']}"
        out = args.output.resolve()
        out.mkdir(parents=True, exist_ok=False)
        (out / "original-launch.json").write_bytes((ROOT / "environment/launch.json").read_bytes())
        for variant, rep in (("default", 1), ("compact", 1), ("compact", 2), ("default", 2)):
            scenes = ("short", "mixed", "burst") if rep == 1 else ("burst", "mixed", "short")
            boot(out / f"r{rep}-{variant}", variant, rep, scenes, trace_profile=(rep == 2))
        URL = primary_url
        after = endpoint("/metrics").decode()
        after_counters = tuple(sorted(line for line in after.splitlines()
                                      if line.startswith("vllm:request_success_total{")))
        write_json(out / "primary-activity.json", {"before": primary_counters, "after": after_counters,
                                                   "unchanged": primary_counters == after_counters})
