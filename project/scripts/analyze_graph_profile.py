"""Compare CUDA replay and direct launch evidence from the diagnostic runs."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path


def summarize(path):
    with gzip.open(path, "rt") as trace:
        events = json.load(trace)["traceEvents"]
    names = Counter(event["name"] for event in events
                    if event.get("cat") in ("cuda_runtime", "cuda_driver") and event.get("ph") == "X")
    graphs = names["cudaGraphLaunch"]
    direct = sum(count for name, count in names.items()
                 if name.startswith(("cudaLaunchKernel", "cuLaunchKernel")))
    kernels = sum(event.get("cat") == "kernel" and event.get("ph") == "X" for event in events)
    assert graphs > 0 and direct > 0 and kernels > 0
    return {
        "trace": path.name, "cuda_graph_launch_calls": graphs,
        "direct_kernel_launch_calls": direct, "gpu_kernel_events": kernels,
    }


def main(root):
    results = {}
    for variant in ("default", "compact"):
        run = root / f"r2-{variant}"
        results[variant] = [summarize(path) for path in sorted(run.glob("traces/*.pt.trace.json.gz"))]
        assert results[variant]
    results["interpretation"] = (
        "Counts refer to CUDA API calls in profiler runs. Piecewise CUDA Graph includes direct kernels "
        "within covered steps, so direct launch counts cannot measure the exact fallback step rate."
    )
    (root / "profile-summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
