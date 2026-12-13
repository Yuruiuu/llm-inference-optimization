"""Calibrate token budgets and run paired admission experiments on a local engine."""
import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/admission-ablation.json").read_text())
BASELINE = json.loads((ROOT / "configs/baseline.json").read_text())
BASE = f"http://{BASELINE['host']}:{BASELINE['port']}"
PORTS = {"length": 8122, "budget": 8123, "adaptive": 8124, "adaptive-alt": 8125,
         "reserve": 8126, "protect": 8127}


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def make_trace(items, phase, rep, scene):
    pool = {}
    for kind in ("short", "long"):
        pool[kind] = [row["id"] for row in items if row["split"] == phase and row["kind"] == kind]
        random.Random(90611 + rep + (137 if kind == "long" else 0)).shuffle(pool[kind])
    calibration = phase == "calibration"
    short_n, long_n = (12, 8) if calibration else (24, 12)
    short_times = [0.12 + i * (0.72 if calibration else 0.58) for i in range(short_n)]
    if scene == "mixed":
        long_times = [0.9 + i * 1.03 for i in range(long_n)]
    elif scene == "heldout":
        # Two long bursts with independently jittered short arrivals.
        long_times = [t + 0.025 * i for t in (2.62, 8.07) for i in range(6)]
        jitter = random.Random(60412 + rep)
        short_times = [t + jitter.uniform(-0.1, 0.1) for t in short_times]
    else:
        per_burst = 4
        times = (1.74, 5.22) if calibration else (1.74, 5.8, 9.86)
        long_times = [t + 0.015 * i for t in times for i in range(per_burst)]
    arrival = [(t, key) for kind, n, slots in (("short", short_n, short_times), ("long", long_n, long_times))
               for t, key in zip(slots, pool[kind][:n])]
    assert len(arrival) == short_n + long_n
    return [{"id": key, "arrival_s": round(t, 5)} for t, key in sorted(arrival)]


def get(url, path, timeout=3):
    with urlopen(url + path, timeout=timeout) as response:
        return response.read()


@contextmanager
def gateway(label, budget, log, trace_admission=False):
    port = PORTS[label]
    policy = label.removesuffix("-alt")
    command = [sys.executable, "scripts/qa_gateway.py", "--policy", policy, "--port", str(port),
               "--capacity", str(CONFIG["capacity"]), "--long-limit", str(CONFIG["long_limit"]),
               "--long-threshold", str(CONFIG["long_threshold"]), "--aging-s", str(CONFIG["aging_s"]),
               "--prefill-budget", str(budget), "--short-reserve", str(CONFIG["short_reserve"])]
    if trace_admission:
        command.append("--trace-admission")
    with log.open("w") as file:
        proc = subprocess.Popen(command, stdout=file, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            if proc.poll() is not None:
                raise RuntimeError(f"{label} exited; see {log}")
            try:
                get(url, "/gateway/stats", timeout=0.5)
                break
            except OSError:
                time.sleep(0.4)
        else:
            raise RuntimeError(f"{label} did not become ready; see {log}")
        yield url
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def start_gateways(stack, output, variants, trace_admission=False):
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    return {"direct": BASE, **{label: stack.enter_context(
        gateway(label, budget, logs / f"{label}.log", trace_admission)) for label, budget in variants.items()}}


def replay(output, source, scene, rep, label, url, namespace, trace_admission=False):
    result_dir = output / label
    if label != "direct":
        before = json.loads(get(url, "/gateway/stats"))
    command = [sys.executable, "scripts/replay_qa.py", "--scenario",
               scene if scene != "heldout" else "burst", "--rep", str(rep),
               "--trace", str(source), "--base-url", url, "--cache-namespace",
               f"{namespace}/{output.name}/{label}", "--retag", "--output", str(result_dir)]
    with (output / f"{label}.log").open("w") as log:
        try:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Replay failed; see {output / (label + '.log')}") from error
    summary = json.loads((result_dir / "summary.json").read_text())
    all_requests = summary["groups"]["all"]
    if all_requests["n"] != all_requests["success"]:
        raise RuntimeError(f"Incomplete replay: {result_dir}")
    if label != "direct":
        after = json.loads(get(url, "/gateway/stats"))
        if any(after[k] for k in ("running", "pending", "prefill_tokens")):
            raise RuntimeError(f"Reservation leak after {result_dir}")
        write(result_dir / "gateway-stats.json", {"before": before, "after": after})
        if trace_admission:
            events = json.loads(get(url, f"/gateway/events?since={before['event_count']}"))
            if [e["seq"] for e in events] != list(range(before["event_count"], after["event_count"])):
                raise RuntimeError(f"Incomplete admission trace: {result_dir}")
            with (result_dir / "admission-events.jsonl").open("w") as file:
                for event in events:
                    file.write(json.dumps(event) + "\n")
    print(f"{output.name} {label} {all_requests['success']}/{all_requests['n']} "
          f"short_p95={summary['groups']['short']['ttft_ms']['p95']} "
          f"long_p95={summary['groups']['long']['ttft_ms']['p95']} goodput={all_requests['goodput_rps']}",
          flush=True)


def selection(run):
    candidates = []
    for label, tokens in zip(("adaptive", "adaptive-alt"), CONFIG["budgets"]):
        all_pass, total_n, seconds = 0, 0, 0.0
        for rep in CONFIG["calibration_repetitions"]:
            d = json.loads((run / "calibration" / f"r{rep}-burst/{label}/summary.json").read_text())
            all_pass += d["groups"]["all"]["slo_pass"]
            total_n += d["groups"]["all"]["success"]
            seconds += d["seconds"]
        candidates.append({"label": label, "budget": tokens, "success": total_n, "slo_pass": all_pass,
                           "aggregate_goodput": round(all_pass / seconds, 6)})
    chosen = max(candidates, key=lambda x: (x["aggregate_goodput"], -x["budget"]))
    return {"budget": chosen["budget"], "criterion": "Calibration goodput, then smaller budget",
            "candidates": candidates}


def rotate(values, offset):
    offset %= len(values)
    return values[offset:] + values[:offset]


def run_phase(run, items, phase, variants, labels, reps, scenes, namespace):
    path = run / phase
    path.mkdir(exist_ok=True)
    with ExitStack() as stack:
        urls = start_gateways(stack, path, variants)
        for rep in reps:
            for scene in rotate(scenes, rep - 1):
                block = path / f"r{rep}-{scene}"
                if (block / "complete.json").is_file():
                    print(f"Preserved {block.name}", flush=True)
                    continue
                if block.exists():
                    interrupted = run / "interrupted"
                    interrupted.mkdir(exist_ok=True)
                    block.rename(interrupted / f"{phase}-{block.name}-{time.time_ns()}")
                block.mkdir()
                trace = block / "source-trace.json"
                write(trace, make_trace(items, phase, rep, scene))
                order = rotate(labels, rep - 1 + scenes.index(scene))
                if rep == 2:
                    order = order[::-1]
                tag = f"{namespace}/{time.time_ns()}"
                for label in order:
                    replay(block, trace, scene, rep, label, urls[label], tag)
                    time.sleep(0.4)
                write(block / "complete.json", {"status": "success", "order": order})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("calibration", "evaluation", "all"), default="all")
    args = parser.parse_args()
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=True)
    path = ROOT / "data/qa/requests.jsonl"
    items = [json.loads(line) for line in path.read_text().splitlines()]
    metadata = {"config": CONFIG, "workload_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = run / "design.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise RuntimeError("The design or workload has changed. Use a new output directory.")
    write(manifest, metadata)
    low, high = CONFIG["budgets"]
    if args.phase in ("calibration", "all"):
        run_phase(run, items, "calibration", {"adaptive": low, "adaptive-alt": high},
                  ["adaptive", "adaptive-alt"], CONFIG["calibration_repetitions"], ["burst"], str(run))
        choice = selection(run)
        write(run / "selection.json", choice)
        print("Frozen budget:", choice["budget"], flush=True)
    if args.phase in ("evaluation", "all"):
        budget = json.loads((run / "selection.json").read_text())["budget"]
        run_phase(run, items, "evaluation", {name: budget for name in ("length", "budget", "adaptive")},
                  CONFIG["evaluation_variants"], CONFIG["evaluation_repetitions"], CONFIG["scenarios"], str(run))


if __name__ == "__main__":
    main()
