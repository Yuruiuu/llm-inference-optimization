"""Check run pairing and rebuild admission metrics from raw requests and samples."""
import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

from replay_qa import SLO, percentile, summary
from run_admission_study import ROOT, make_trace, selection

COUNTERS = ("first_content_releases", "completion_releases", "aged_long_dispatches",
            "long_budget_blocks", "short_budget_blocks", "reserve_blocks")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def arrivals(trace):
    return [(row["id"], row["arrival_s"]) for row in trace]


def check_run(folder, expected, label, budget, capacity):
    requests = rows(folder / "requests.jsonl")
    trace = read(folder / "trace.json")
    assert arrivals(trace) == expected
    assert [(req["id"], round(req["scheduled_s"], 5)) for req in requests] == expected
    metrics = read(folder / "metrics.json")
    samples = read(folder / "samples.json")
    report = summary(requests, metrics["before"], metrics["after"], samples)
    original = read(folder / "summary.json")
    assert report == {key: original[key] for key in report}
    assert all(r["ok"] and r["response"].strip() for r in requests)
    entry = {"peak_prefill_tokens": 0, "peak_running": 0}
    entry.update({key: 0 for key in COUNTERS})
    if label != "direct":
        assert all(r["gateway_prompt_tokens"] == r["billed_prompt_tokens"] for r in requests)
        gateway = read(folder / "gateway-stats.json")
        before, after = gateway["before"], gateway["after"]
        assert after["admitted"] - before["admitted"] == len(requests)
        assert all(after[key] == 0 for key in ("running", "prefill_tokens", "pending"))
        assert after["peak_running"] <= capacity
        entry.update({key: after[key] - before[key] for key in COUNTERS})
        entry["peak_prefill_tokens"] = after["peak_prefill_tokens"]
        entry["peak_running"] = after["peak_running"]
        if label in ("budget", "reserve", "protect", "adaptive"):
            assert entry["first_content_releases"] == len(requests)
            assert entry["completion_releases"] == 0
            assert after["peak_prefill_tokens"] <= budget
    return requests, report, entry


def aggregate(blocks):
    med = statistics.median
    requested = sum(report["groups"]["all"]["n"] for _, report, _ in blocks)
    passed = sum(report["groups"]["all"]["slo_pass"] for _, report, _ in blocks)
    scores = {
        "repetitions": len(blocks), "requests": requested, "slo_pass": passed,
        "success": sum(report["groups"]["all"]["success"] for _, report, _ in blocks),
        "goodput_rps": med(r["groups"]["all"]["goodput_rps"] for _, r, _ in blocks),
        "goodput_values": [r["groups"]["all"]["goodput_rps"] for _, r, _ in blocks],
        "throughput_rps": med(r["throughput_rps"] for _, r, _ in blocks),
        "algorithm_counters": {key: sum(s[key] for _, _, s in blocks) for key in COUNTERS},
        "peak_prefill_tokens": max(s["peak_prefill_tokens"] for _, _, s in blocks),
        "peak_running": max(s["peak_running"] for _, _, s in blocks),
    }
    for kind in ("short", "long"):
        groups = [report["groups"][kind] for _, report, _ in blocks]
        queue = [
            percentile([r["gateway_queue_ms"] for r in requests
                        if r["kind"] == kind and "gateway_queue_ms" in r], 0.95)
            for requests, _, _ in blocks
        ]
        scores[kind] = {
            "ttft_p95_ms": med(g["ttft_ms"]["p95"] for g in groups),
            "ttft_p95_values_ms": [g["ttft_ms"]["p95"] for g in groups],
            "tpot_p95_ms": med(g["tpot_ms"]["p95"] for g in groups),
            "slo_pass": sum(g["slo_pass"] for g in groups),
            "ttft_slo_pass": sum(r["ttft_ms"] <= SLO[kind]["ttft_ms"]
                                 for requests, _, _ in blocks for r in requests if r["kind"] == kind),
            "requests": sum(g["n"] for g in groups),
            "gateway_wait_p95_ms": med(queue) if queue[0] is not None else None,
            "max_gateway_wait_ms": max((r.get("gateway_queue_ms", 0) for requests, _, _ in blocks
                                        for r in requests if r["kind"] == kind), default=0),
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    design = read(run / "design.json")
    config = design["config"]
    request_file = ROOT / "data/qa/requests.jsonl"
    assert hashlib.sha256(request_file.read_bytes()).hexdigest() == design["workload_sha256"]
    items = rows(request_file)
    selected = read(run / "selection.json")
    assert selected == selection(run)
    calibration_labels = ("adaptive", "adaptive-alt")
    for rep in config["calibration_repetitions"]:
        block = run / "calibration" / f"r{rep}-burst"
        source = read(block / "source-trace.json")
        assert source == make_trace(items, "calibration", rep, "burst")
        for label, budget in zip(calibration_labels, config["budgets"]):
            check_run(block / label, arrivals(source), "adaptive", budget, config["capacity"])
    by_scene = defaultdict(lambda: defaultdict(list))
    summary_rows = []
    tags = set()
    for rep in config["evaluation_repetitions"]:
        for scene in config["scenarios"]:
            block = run / "evaluation" / f"r{rep}-{scene}"
            assert set(read(block / "complete.json")["order"]) == set(config["evaluation_variants"])
            source = read(block / "source-trace.json")
            assert source == make_trace(items, "evaluation", rep, scene)
            expected = arrivals(source)
            reference_tokens = None
            for label in config["evaluation_variants"]:
                folder = block / label
                cache_tags = {event["cache_tag"] for event in read(folder / "trace.json")}
                assert len(cache_tags) == 1 and tags.isdisjoint(cache_tags)
                tags.update(cache_tags)
                result = check_run(folder, expected, label, selected["budget"], config["capacity"])
                by_scene[scene][label].append(result)
                token_counts = {r["id"]: r["billed_prompt_tokens"] for r in result[0]}
                if reference_tokens is None:
                    reference_tokens = token_counts
                report = result[1]
                summary_rows.append({
                    "rep": rep, "scenario": scene, "variant": label,
                    "short_ttft_p95_ms": report["groups"]["short"]["ttft_ms"]["p95"],
                    "long_ttft_p95_ms": report["groups"]["long"]["ttft_ms"]["p95"],
                    "goodput_rps": report["groups"]["all"]["goodput_rps"],
                    "slo_pass": report["groups"]["all"]["slo_pass"],
                    "success": report["groups"]["all"]["success"],
                    "max_prompt_delta_vs_direct": max(abs(value - reference_tokens[key])
                                                          for key, value in token_counts.items()),
                })
    output = {scene: {label: aggregate(data) for label, data in labels.items()}
              for scene, labels in by_scene.items()}
    (run / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    with (run / "repetitions.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary_rows[0])
        writer.writeheader()
        writer.writerows(summary_rows)


if __name__ == "__main__":
    main()
