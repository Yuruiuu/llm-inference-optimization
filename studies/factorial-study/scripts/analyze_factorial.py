"""Recompute paired 2×2 effects and link request timing to gateway queue state."""
import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from analyze_admission_study import aggregate, arrivals, check_run, read, rows
from replay_qa import SLO
from run_admission_study import ROOT, make_trace, write
from run_factorial import DESIGN, ordering

MEDIAN = statistics.median
METRICS = {
    "short_ttft_p95_ms": ("short", "ttft_p95_ms"),
    "long_ttft_p95_ms": ("long", "ttft_p95_ms"),
    "long_wait_p95_ms": ("long", "gateway_wait_p95_ms"),
    "short_ttft_pass_pct": ("short_ttft_pass_pct",),
    "goodput_rps": ("goodput_rps",),
}


def queue_evidence(events, requests, variant, stats):
    """Summarize intervals from event transitions and preserve priority windows."""
    assert [e["seq"] for e in events] == list(range(stats["before"]["event_count"],
                                                        stats["after"]["event_count"]))
    assert all(e["time_s"] <= n["time_s"] for e, n in zip(events, events[1:]))
    assert all(0 <= e["running"] <= DESIGN["capacity"] and
               0 <= e["prefill_tokens"] <= DESIGN["prefill_budget"] for e in events)
    phases = Counter(e["event"] for e in events)
    count = len(requests)
    assert phases["queued"] == phases["admit"] + phases["aged_admit"] == phases["completed"] == count
    if variant != "length":
        assert phases["first_content"] == count
    assert phases["protection_block"] == phases["protection_unblock"]
    if variant not in ("protect", "adaptive"):
        assert phases["protection_block"] == 0
    if variant not in ("reserve", "adaptive"):
        assert phases["reserve_block"] == 0
    shorts = [e for e in events if e["kind"] == "short"]
    short_admits = [e for e in shorts if e["event"] == "admit"]
    queued = {e["ticket"]: e for e in events if e["event"] == "queued"}
    final = events[-1]
    assert not final["short_pending"] and not final["long_pending"] and not final["running"]
    assert not final["prefill_tokens"]
    evidence = {
        "short_queue_nonempty_ms": 0.0, "short_queue_ms_times_requests": 0.0,
        "protection_block_ms": 0.0, "protection_and_short_queue_ms": 0.0,
        "reserve_block_attempts": phases["reserve_block"],
        "aged_long_dispatch_events": phases["aged_admit"],
        "aged_long_dispatch_with_short_pending": 0,
    }
    blocking = False
    origin = events[0]["time_s"]
    priority = []
    for index, (event, following) in enumerate(zip(events, events[1:])):
        dt = (following["time_s"] - event["time_s"]) * 1_000
        pending = event["short_pending"]
        if event["event"] == "protection_block":
            assert not blocking
            blocking = True
        elif event["event"] == "protection_unblock":
            assert blocking
            blocking = False
        evidence["short_queue_nonempty_ms"] += dt if pending else 0
        evidence["short_queue_ms_times_requests"] += pending * dt
        if blocking:
            evidence["protection_block_ms"] += dt
            evidence["protection_and_short_queue_ms"] += dt if pending else 0
        if event["event"] == "aged_admit":
            time_s = event["time_s"]
            next_short = next((s for s in short_admits if s["seq"] > event["seq"]), None)
            previous = events[index - 1]
            evidence["aged_long_dispatch_with_short_pending"] += int(pending > 0)
            priority.append({
                "long_ticket": event["ticket"], "time_since_first_enqueue_ms": 1_000 * (time_s - origin),
                "long_wait_ms": 1_000 * (time_s - queued[event["ticket"]]["time_s"]),
                "pending_short_before": previous["short_pending"], "pending_short_after": pending,
                "next_short_admit_ms": 1_000 * (next_short["time_s"] - time_s) if next_short else None,
                "short_wait_at_next_admit_ms": 1_000 * (next_short["time_s"] - queued[next_short["ticket"]]["time_s"])
                                            if next_short else None,
            })
    assert not blocking
    short_requests = [r for r in requests if r["kind"] == "short"]
    ttft_limit = SLO["short"]["ttft_ms"]
    evidence["short_ttft_miss_with_queue_at_least_slo"] = sum(
        r["ttft_ms"] > ttft_limit and r["gateway_queue_ms"] >= ttft_limit for r in short_requests)
    evidence["short_ttft_miss_with_queue_below_slo"] = sum(
        r["ttft_ms"] > ttft_limit and r["gateway_queue_ms"] < ttft_limit for r in short_requests)
    client_wait = sum(r["gateway_queue_ms"] for r in short_requests)
    # Header time is rounded and a few microseconds later than the admission event.
    assert abs(client_wait - evidence["short_queue_ms_times_requests"]) < 20
    return evidence, priority


def lookup(item, path):
    for field in path:
        item = item[field]
    return item


def factorial(by_block):
    result = {}
    for name, path in METRICS.items():
        effects = []
        for variants in by_block:
            a, b, c, d = (lookup(variants[label], path) for label in ("budget", "reserve", "protect", "adaptive"))
            effects.append({
                "reserve_when_protection_off": b - a, "reserve_when_protection_on": d - c,
                "protection_when_reserve_off": c - a, "protection_when_reserve_on": d - b,
                "interaction": (d - c) - (b - a),
            })
        result[name] = {name: {"median": round(MEDIAN(item[name] for item in effects), 4),
                                "by_rep": [round(item[name], 4) for item in effects]}
                        for name in effects[0]}
    return result


def analyze(out):
    design = read(out / "design.json")
    assert design["config"] == DESIGN
    workload = ROOT / "data/qa/requests.jsonl"
    assert hashlib.sha256(workload.read_bytes()).hexdigest() == design["workload_sha256"]
    items = rows(workload)
    raw = defaultdict(lambda: defaultdict(list))
    mechanisms = defaultdict(lambda: defaultdict(list))
    by_block = defaultdict(list)
    priority_rows, flat = [], []
    unique_tags = set()
    for i, (rep, scene) in enumerate(DESIGN["blocks"]):
        folder = out / "evaluation" / f"r{rep}-{scene}"
        assert read(folder / "complete.json")["order"] == ordering(i)
        source = read(folder / "source-trace.json")
        assert source == make_trace(items, "evaluation", rep, scene)
        scores = {}
        prompt_by_id = None
        for label in DESIGN["variants"]:
            variant_dir = folder / label
            tags = {e["cache_tag"] for e in read(variant_dir / "trace.json")}
            assert len(tags) == 1 and tags.isdisjoint(unique_tags)
            unique_tags.update(tags)
            data = check_run(variant_dir, arrivals(source), label, DESIGN["prefill_budget"], DESIGN["capacity"])
            true_lengths = {r["id"]: r["billed_prompt_tokens"] for r in data[0]}
            if prompt_by_id is None:
                prompt_by_id = true_lengths
            max_prompt_delta = max(abs(n - prompt_by_id[id]) for id, n in true_lengths.items())
            raw[scene][label].append(data)
            evidence, priority = queue_evidence(rows(variant_dir / "admission-events.jsonl"), data[0], label,
                                               read(variant_dir / "gateway-stats.json"))
            mechanisms[scene][label].append(evidence)
            score = aggregate([data])
            score["short_ttft_pass_pct"] = 100 * score["short"]["ttft_slo_pass"] / score["short"]["requests"]
            scores[label] = score
            flat.append({"rep": rep, "scenario": scene, "variant": label,
                         "max_prompt_delta_vs_length": max_prompt_delta,
                         **{name: lookup(score, path) for name, path in METRICS.items()},
                         **{name: round(val, 4) for name, val in evidence.items()}})
            priority_rows.extend({"rep": rep, "scenario": scene, "variant": label, **row} for row in priority)
        by_block[scene].append(scores)
    outcome = {}
    for scene, variants in raw.items():
        performance = {label: aggregate(metrics) for label, metrics in variants.items()}
        for label, measures in mechanisms[scene].items():
            performance[label]["queue_evidence"] = {
                key: {
                    "median": round(MEDIAN(m[key] for m in measures), 4),
                    "sum": round(sum(m[key] for m in measures), 4),
                } for key in measures[0]
            }
            windows = [r["next_short_admit_ms"] for r in priority_rows
                       if r["scenario"] == scene and r["variant"] == label
                       and r["pending_short_after"] and r["next_short_admit_ms"] is not None]
            performance[label]["queue_evidence"]["next_short_admit_with_pending_median_ms"] = MEDIAN(windows) if windows else None
        outcome[scene] = {"strategies": performance, "paired_factor_effects": factorial(by_block[scene])}
    write(out / "summary.json", outcome)
    for name, data in (("repetitions.csv", flat), ("priority-windows.csv", priority_rows)):
        if data:
            with (out / name).open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    analyze(parser.parse_args().results)
