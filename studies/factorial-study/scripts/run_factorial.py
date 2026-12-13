"""Run two-factor admission ablation and a fixed-count reference on one engine."""
import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path

from run_admission_study import BASE, ROOT, get, make_trace, replay, rotate, start_gateways, write

DESIGN = json.loads((ROOT / "configs/factorial.json").read_text())


def setup(out):
    workload = ROOT / "data/qa/requests.jsonl"
    items = [json.loads(line) for line in workload.read_text().splitlines()]
    design = {"config": DESIGN, "workload_sha256": hashlib.sha256(workload.read_bytes()).hexdigest()}
    manifest = out / "design.json"
    if manifest.exists() and design != json.loads(manifest.read_text()):
        raise RuntimeError("Design changed; use a fresh output directory.")
    write(manifest, design)
    return items


def ordering(index):
    labels = DESIGN["variants"]
    if index < len(labels):
        return rotate(labels, index)
    return labels[::-1]


def run(out):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    get(BASE, "/health")
    items = setup(out)
    evaluation = out / "evaluation"
    evaluation.mkdir(exist_ok=True)
    with ExitStack() as stack:
        urls = start_gateways(stack, evaluation, dict.fromkeys(DESIGN["variants"], DESIGN["prefill_budget"]),
                              trace_admission=True)
        for index, (rep, scene) in enumerate(DESIGN["blocks"]):
            block = evaluation / f"r{rep}-{scene}"
            if (block / "complete.json").is_file():
                print(f"Preserved {block.name}", flush=True)
                continue
            if block.exists():
                interrupted = out / "interrupted"
                interrupted.mkdir(exist_ok=True)
                block.rename(interrupted / f"{block.name}-{time.time_ns()}")
            block.mkdir()
            path = block / "source-trace.json"
            write(path, make_trace(items, "evaluation", rep, scene))
            order = ordering(index)
            namespace = f"{out}/{time.time_ns()}"
            for label in order:
                replay(block, path, scene, rep, label, urls[label], namespace, trace_admission=True)
                time.sleep(0.4)
            write(block / "complete.json", {"status": "success", "order": order})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
