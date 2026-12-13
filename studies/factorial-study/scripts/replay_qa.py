"""Open-loop replay of fixed document QA arrivals against one local vLLM server."""
import argparse
import asyncio
import datetime
import hashlib
import json
import math
import random
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/baseline.json").read_text())
BASE = f"http://{CONFIG['host']}:{CONFIG['port']}"
SLO = {"short": {"ttft_ms": 200, "tpot_ms": 30}, "long": {"ttft_ms": 1000, "tpot_ms": 30}}
TIMERS = {
    "queue": "request_queue_time_seconds",
    "prefill": "request_prefill_time_seconds",
    "decode": "request_decode_time_seconds",
}
GAUGES = ("num_requests_running", "num_requests_waiting", "gpu_cache_usage_perc")


def make_trace(items, scenario, rep):
    split = "calibration" if scenario == "pilot" else "evaluation"
    pool = defaultdict(list)
    for row in items:
        if row["split"] == split:
            pool[row["kind"]].append(row)
    for kind, rows in pool.items():
        random.Random(4801 + rep + (100 if kind == "long" else 0)).shuffle(rows)
    if scenario == "pilot":
        events = [(index * 1.6, row) for index, row in enumerate(pool["short"][:8])]
        events += [(13 + index * 2.2, row) for index, row in enumerate(pool["long"][:6])]
    else:
        events = [(0.75 * index + 0.12, row) for index, row in enumerate(pool["short"][:32])]
        if scenario == "mixed":
            events += [(2.4 + index * 1.4, row) for index, row in enumerate(pool["long"][:15])]
        if scenario == "burst":
            events += [(0.75 * (4 + group * 8) + slot * 0.015, row)
                       for group in range(3)
                       for slot, row in enumerate(pool["long"][group * 5:group * 5 + 5])]
    events.sort(key=lambda event: event[0])
    return [{"arrival_s": round(at, 5), "id": row["id"]} for at, row in events]


def gpu_snapshot():
    values = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
        text=True, timeout=4,
    ).splitlines()[0].split(",")
    return dict(zip(("util_pct", "mem_mib", "power_w"), (float(value) for value in values)))


def now():
    return datetime.datetime.now().astimezone().isoformat()


async def read_metrics(session):
    series = defaultdict(float)
    async with session.get(BASE + "/metrics") as response:
        response.raise_for_status()
        for line in (await response.text()).splitlines():
            if not line.startswith("vllm:"):
                continue
            metric, value, *_ = line.split()
            key = metric.split("{", 1)[0].removeprefix("vllm:")
            if key in GAUGES or key.endswith(("_sum", "_count", "_total")):
                series[key] += float(value)
    return dict(series)


async def poll(session, origin, samples):
    while True:
        sample = {"time_s": time.perf_counter() - origin}
        try:
            sample["metrics"], sample["gpu"] = await asyncio.gather(
                read_metrics(session), asyncio.to_thread(gpu_snapshot))
        except Exception as error:
            sample["error"] = repr(error)
        samples.append(sample)
        await asyncio.sleep(0.5)


async def send(session, target, row, origin, cache_tag):
    await asyncio.sleep(max(0, target - time.perf_counter()))
    sent = time.perf_counter()
    result = {"id": row["id"], "kind": row["kind"], "prompt_tokens_expected": row["prompt_tokens"],
              "scheduled_s": target-origin, "sent_s": sent-origin,
              "dispatch_lag_ms": (sent-target)*1000, "ok": False}
    chunks = []
    first = last = None
    usage = None
    done = False
    chat = [dict(message) for message in row["messages"]]
    if cache_tag:
        chat[0]["content"] = f"Batch reference: {cache_tag}. Ignore this reference when answering. " + chat[0]["content"]
    payload = {
        "model": CONFIG["served_model_name"], "messages": chat,
        "temperature": 0, "max_tokens": row["max_tokens"], "stream": True,
        "stream_options": {"include_usage": True},
    }
    try:
        async with session.post(BASE + "/v1/chat/completions", json=payload) as response:
            result["http_status"] = response.status
            for header, field in (("X-Gateway-Queue-Ms", "gateway_queue_ms"),
                                  ("X-Gateway-Prompt-Tokens", "gateway_prompt_tokens")):
                if header in response.headers:
                    result[field] = float(response.headers[header])
            if response.status != 200:
                raise RuntimeError((await response.text())[:500])
            async for raw in response.content:
                if not raw.startswith(b"data:"):
                    continue
                line = raw[5:].strip()
                if line == b"[DONE]":
                    done = True
                    break
                event = json.loads(line)
                usage = event.get("usage") or usage
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                for choice in event.get("choices", []):
                    content = choice.get("delta", {}).get("content")
                    if content:
                        last = time.perf_counter()
                        first = last if first is None else first
                        chunks.append(content)
                    if choice.get("finish_reason"):
                        result["finish_reason"] = choice["finish_reason"]
        if not done or not chunks or not usage:
            raise RuntimeError("Missing SSE completion, output content, or token usage")
        count = usage["completion_tokens"]
        result.update(ok=True, ttft_ms=(first-target)*1000,
                      tpot_ms=(last-first)*1000/(count-1) if count > 1 else None,
                      billed_prompt_tokens=usage["prompt_tokens"], output_tokens=count,
                      response="".join(chunks), reference_answers=row["reference_answers"])
    except Exception as error:
        result["error"] = repr(error)
    end = time.perf_counter()
    result["end_s"] = end-origin
    result["e2e_ms"] = (end-target)*1000
    return result


def percentile(values, p):
    values = sorted(values)
    return round(values[math.ceil(len(values)*p)-1], 3) if values else None


def group_stats(rows, seconds):
    good = [row for row in rows if row["ok"]]
    passed = sum(row["ttft_ms"] <= SLO[row["kind"]]["ttft_ms"] and
                 (row["tpot_ms"] is None or row["tpot_ms"] <= SLO[row["kind"]]["tpot_ms"])
                 for row in good)
    stats = {"n": len(rows), "success": len(good), "slo_pass": passed,
             "slo_pass_pct": round(100*passed/len(rows), 2), "goodput_rps": round(passed/seconds, 3)}
    for key in ("ttft_ms", "tpot_ms", "e2e_ms"):
        values = [row[key] for row in good if row[key] is not None]
        stats[key] = {name: percentile(values, p) for name, p in (("p50", .5), ("p95", .95), ("p99", .99))}
    stats["output_tokens_p50"] = percentile([row["output_tokens"] for row in good], .5)
    stats["dispatch_lag_p95_ms"] = percentile([row["dispatch_lag_ms"] for row in rows], .95)
    return stats


def summary(rows, before, after, samples):
    seconds = max(row["end_s"] for row in rows)
    result = {"seconds": round(seconds, 3), "groups": {"all": group_stats(rows, seconds)},
              "throughput_rps": round(sum(row["ok"] for row in rows)/seconds, 3),
              "output_tokens_per_s": round(sum(row.get("output_tokens", 0) for row in rows)/seconds, 3)}
    for kind in ("short", "long"):
        group = [row for row in rows if row["kind"] == kind]
        if group:
            result["groups"][kind] = group_stats(group, seconds)
    result["server_mean_ms"] = {}
    for label, timer in TIMERS.items():
        count = after.get(timer+"_count", 0)-before.get(timer+"_count", 0)
        total = after.get(timer+"_sum", 0)-before.get(timer+"_sum", 0)
        result["server_mean_ms"][label] = {"count": count, "mean_ms": round(total*1000/count, 3) if count else None}
    result["prefix_cache"] = {
        label: int(after.get("gpu_prefix_cache_"+label+"_total", 0)-before.get("gpu_prefix_cache_"+label+"_total", 0))
        for label in ("queries", "hits")}
    result["max_gauges"] = {name: max((s.get("metrics", {}).get(name, 0) for s in samples), default=0) for name in GAUGES}
    gpu = [s["gpu"]["util_pct"] for s in samples if "gpu" in s]
    result["gpu_util_pct"] = {"mean": round(statistics.mean(gpu), 2) if gpu else None, "max": max(gpu, default=None)}
    return result


async def run(args):
    import aiohttp

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    items = [json.loads(line) for line in (ROOT/"data/qa/requests.jsonl").read_text().splitlines()]
    by_id = {row["id"]: row for row in items}
    trace = json.loads(Path(args.trace).read_text()) if args.trace else make_trace(items, args.scenario, args.rep)
    if args.retag or (not args.trace and args.scenario != "pilot"):
        cache_tag = hashlib.sha256(f"{args.cache_namespace}:{args.scenario}:{args.rep}".encode()).hexdigest()[:16]
        trace = [dict(event, cache_tag=cache_tag) for event in trace]
    (output/"trace.json").write_text(json.dumps(trace, indent=2)+"\n")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=75),
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        async with session.get(BASE+"/health") as response:
            response.raise_for_status()
        before = await read_metrics(session)
        if any(before.get(name) for name in GAUGES[:2]):
            raise RuntimeError("The baseline engine is already handling requests")
        samples = []
        origin = time.perf_counter()+0.3
        monitor = asyncio.create_task(poll(session, origin, samples))
        try:
            rows = await asyncio.gather(*(send(session, origin+e["arrival_s"], by_id[e["id"]], origin, e.get("cache_tag")) for e in trace))
            await asyncio.sleep(0.5)
            after = await read_metrics(session)
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
    with (output/"requests.jsonl").open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False)+"\n")
    (output/"samples.json").write_text(json.dumps(samples)+"\n")
    (output/"metrics.json").write_text(json.dumps({"before": before, "after": after}, indent=2)+"\n")
    report = dict(time=now(), scenario=args.scenario, rep=args.rep, slo=SLO, **summary(rows, before, after, samples))
    (output/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report), flush=True)
    if not any(row["ok"] for row in rows):
        raise SystemExit("All requests failed. See requests.jsonl.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("pilot", "short", "mixed", "burst"), required=True)
    parser.add_argument("--rep", type=int, default=1)
    parser.add_argument("--trace", help="Replay an existing trace.json instead of generating one")
    parser.add_argument("--cache-namespace", default="baseline-20261208")
    parser.add_argument("--base-url", default=BASE)
    parser.add_argument("--retag", action="store_true", help="Use a fresh cache namespace for an existing trace")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    BASE = args.base_url.rstrip("/")
    asyncio.run(run(args))
