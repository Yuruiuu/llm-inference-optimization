"""Rebuild report tables in a temporary copy and compare against the archive."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from replay_qa import summary
from verify_outputs import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "qa-baseline"
GATEWAY = "qa-gateway"
GRAPH = "qa-graph-20261211"
COMBO = "qa-graph-combination-20261211"
PROFILER = "qa-profiler"
QUALITY = "qa-output-check"

ANALYSES = (
    ("analyze_qa.py", BASELINE, "overview.json", ()),
    ("analyze_gateway.py", GATEWAY, "calibration-summary.json", ("calibration",)),
    ("select_qa_gateway.py", GATEWAY, "selection.json", ()),
    ("analyze_gateway.py", GATEWAY, "evaluation-summary.json", ("evaluation",)),
    ("analyze_qa_profile.py", PROFILER, "trace-summary.json", ()),
    ("analyze_graph_study.py", GRAPH, "summary.json", ()),
    ("analyze_graph_profile.py", GRAPH, "profile-summary.json", ()),
    ("analyze_graph_combination.py", COMBO, "summary.json", ()),
)


def load(path):
    return json.loads(path.read_text())


def equal(actual, expected):
    if actual.suffix == ".json":
        matched = load(actual) == load(expected)
    else:
        matched = actual.read_bytes() == expected.read_bytes()
    if not matched:
        raise ValueError(f"Archive mismatch: {expected.relative_to(ROOT)}")


def verify_replay(directory):
    requests = read_jsonl(directory / "requests.jsonl")
    trace = load(directory / "trace.json")
    if not trace or [event["id"] for event in trace] != [row["id"] for row in requests]:
        raise ValueError(f"Request order or count mismatch: {directory}")
    metrics = load(directory / "metrics.json")
    samples = load(directory / "samples.json")
    rebuilt = summary(requests, metrics["before"], metrics["after"], samples)
    expected = load(directory / "summary.json")
    if any(value != expected[key] for key, value in rebuilt.items()):
        raise ValueError(f"Run summary mismatch: {directory}")


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON verification receipt")
    args = parser.parse_args()
    data = ROOT / "data/qa"
    checked = []
    for name, source in load(data / "manifest.json")["sources"].items():
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Source checksum mismatch: {name}")
        checked.append(name)
    results = ROOT / "results"
    replay_dirs = sorted(path.parent for path in results.rglob("metrics.json"))
    for directory in replay_dirs:
        verify_replay(directory)

    summaries = []
    with tempfile.TemporaryDirectory(prefix="qa-archive-") as tmp:
        scratch = Path(tmp)
        shutil.copytree(results, scratch / "results")
        for script, study, report, options in ANALYSES:
            staged = scratch / "results" / study
            run(ROOT / "scripts" / script, staged, *options)
            equal(staged / report, results / study / report)
            summaries.append(f"{study}/{report}")
        quality = scratch / QUALITY
        run(ROOT / "scripts/verify_outputs.py", "--root", ROOT, "--output", quality)
        for filename in ("summary.json", "paired-outputs.jsonl"):
            equal(quality / filename, results / QUALITY / filename)
            summaries.append(f"{QUALITY}/{filename}")
    receipt = {
        "passed": True, "upstream_data_sha256": checked,
        "matching_replay_summaries": len(replay_dirs), "matching_reports": summaries,
    }
    output = json.dumps(receipt, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
