"""Summarize CUDA activity in the engine's separately recorded Kineto trace."""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path


def analyze(path):
    with gzip.open(path, "rt") as trace:
        events = json.load(trace)["traceEvents"]
    kernels = [event for event in events
               if event.get("cat") == "kernel" and event.get("ph") == "X" and event.get("dur", 0) > 0]
    if not kernels:
        raise RuntimeError(f"No CUDA kernels were recorded in {path}")
    runtime = Counter(event["name"] for event in events
                      if event.get("cat") == "cuda_runtime" and event.get("ph") == "X")
    intervals = sorted((event["ts"], event["ts"] + event["dur"]) for event in kernels)
    start, end = intervals[0]
    first = start
    active = 0
    gaps = []
    for left, right in intervals[1:]:
        if left > end:
            active += end - start
            gaps.append(left - end)
            start, end = left, right
        else:
            end = max(end, right)
    active += end - start
    names = Counter()
    for event in kernels:
        names[event["name"]] += event["dur"]
    return {
        "file": path.name,
        "kernel_events": len(kernels),
        "kernel_window_ms": round((end-first)/1000, 3),
        "kernel_active_union_ms": round(active/1000, 3),
        "kernel_gaps_over_1ms": sum(gap > 1000 for gap in gaps),
        "longest_kernel_gap_ms": round(max(gaps, default=0)/1000, 3),
        "cuda_graph_launch_calls": runtime["cudaGraphLaunch"],
        "cuda_kernel_launch_calls": sum(n for key,n in runtime.items() if key.startswith("cudaLaunchKernel")),
        "top_kernels_by_total_ms": [{"kernel": name, "total_ms": round(duration/1000, 3)}
                                     for name, duration in names.most_common(6)],
        "scope": "Diagnostic trace includes client arrivals, engine idle time and profiler overhead. GPU gaps do not isolate CPU launch overhead.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    paths = sorted(args.directory.glob("traces/*.pt.trace.json.gz"))
    if not paths:
        raise SystemExit("No Kineto traces were saved.")
    report = [analyze(path) for path in paths]
    (args.directory/"trace-summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
