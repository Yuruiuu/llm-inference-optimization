"""Aggregate paired gateway evaluations and validate request and engine accounting."""

import argparse
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * 0.95) - 1] if ordered else None


def answer_token_f1(row):
    def tokens(text):
        return Counter(word for word in re.findall(r"\w+", text.casefold()) if word not in {"a", "an", "the"})

    response = tokens(row["response"])
    best = 0.0
    for reference in row["reference_answers"]:
        expected = tokens(reference)
        denominator = sum(response.values()) + sum(expected.values())
        if denominator:
            best = max(best, 2 * sum((response & expected).values()) / denominator)
    return best


def run_record(path, variant):
    summary = read(path / "summary.json")
    trace = read(path / "trace.json")
    rows = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    assert [(e["id"], e["arrival_s"]) for e in trace] == [
        (row["id"], round(row["scheduled_s"], 5)) for row in rows
    ]
    assert summary["server_mean_ms"]["queue"]["count"] == sum(row["ok"] for row in rows)
    if variant != "direct":
        successful = [row for row in rows if row["ok"]]
        assert all(row["gateway_prompt_tokens"] == row["billed_prompt_tokens"] for row in successful)
    return trace, rows, summary


def summarize(records):
    med = statistics.median
    values = [summary for rows, summary in records]
    result = {
        "runs": len(records),
        "throughput_rps": round(med(x["throughput_rps"] for x in values), 3),
        "goodput_rps": round(med(x["groups"]["all"]["goodput_rps"] for x in values), 3),
        "goodput_by_run": [x["groups"]["all"]["goodput_rps"] for x in values],
        "engine_queue_mean_ms": med(x["server_mean_ms"]["queue"]["mean_ms"] for x in values),
        "engine_prefill_mean_ms": med(x["server_mean_ms"]["prefill"]["mean_ms"] for x in values),
        "cache_hit_pct_by_run": [
            round(100 * x["prefix_cache"]["hits"] / max(1, x["prefix_cache"]["queries"]), 2)
            for x in values
        ],
    }
    for kind in ("short", "long"):
        scores = [x["groups"][kind] for x in values if kind in x["groups"]]
        if not scores:
            continue
        queue = [p95([row["gateway_queue_ms"] for row in rows
                      if row["kind"] == kind and "gateway_queue_ms" in row]) for rows, _ in records]
        relevant = [row for rows, _ in records for row in rows if row["kind"] == kind and row["ok"]]
        result[kind] = {
            **{key: sum(score[key] for score in scores) for key in ("n", "success", "slo_pass")},
            "ttft_p95_ms": med(x["ttft_ms"]["p95"] for x in scores),
            "output_tokens_mean": round(statistics.mean(row["output_tokens"] for row in relevant), 3),
            "answer_token_f1_mean": round(statistics.mean(answer_token_f1(row) for row in relevant), 4),
            "max_gateway_queue_ms": max((row.get("gateway_queue_ms", 0) for row in relevant), default=0),
            "ttft_p95_by_run_ms": [x["ttft_ms"]["p95"] for x in scores],
            "tpot_p95_ms": med(x["tpot_ms"]["p95"] for x in scores),
            "gateway_queue_p95_ms": med(queue) if all(x is not None for x in queue) else None,
        }
    return result


def paired_outputs(records, baseline):
    matched = identical = 0
    for (rows, _), (baseline_rows, _) in zip(records, baseline):
        assert [r["id"] for r in rows] == [r["id"] for r in baseline_rows]
        for row, base in zip(rows, baseline_rows):
            if row["ok"] and base["ok"]:
                matched += 1
                identical += row["response"].strip() == base["response"].strip()
    return {"matched": matched, "identical": identical}


def main(root, phase):
    if phase == "calibration":
        output = {}
        for variant in ("direct", "fifo", "length1", "length2", "length3"):
            _, rows, summary = run_record(root / phase / variant, variant)
            output[variant] = summarize([(rows, summary)])
    else:
        grouped = {}
        tags = set()
        for round_path in sorted((root / phase).glob("r*-*")):
            scenario = round_path.name.split("-", 1)[1]
            comparable = []
            assert len(list(round_path.glob("*/summary.json"))) == 3
            for path in sorted(round_path.glob("*/summary.json")):
                variant = path.parent.name
                trace, rows, summary = run_record(path.parent, variant)
                comparable.append([(x["id"], x["arrival_s"]) for x in trace])
                cache_tags = {x["cache_tag"] for x in trace}
                assert len(cache_tags) == 1 and tags.isdisjoint(cache_tags)
                tags.update(cache_tags)
                grouped.setdefault(scenario, {}).setdefault(variant, []).append((rows, summary))
            assert comparable[0] == comparable[1] == comparable[2]
        assert len(tags) == 27
        output = {
            scenario: {
                variant: dict(summarize(records), paired_output=paired_outputs(records, variants["direct"]))
                for variant, records in variants.items()
            }
            for scenario, variants in grouped.items()
        }
    (root / f"{phase}-summary.json").write_text(json.dumps(output, indent=2) + "\n")
    for scenario, variants in ([("calibration", output)] if phase == "calibration" else output.items()):
        for variant, values in variants.items():
            short, long = values["short"], values.get("long")
            print(scenario, variant, "short p95", short["ttft_p95_ms"],
                  "short SLO", f"{short['slo_pass']}/{short['n']}",
                  "long SLO", f"{long['slo_pass']}/{long['n']}" if long else "-",
                  "long p95", long["ttft_p95_ms"] if long else "-",
                  "goodput", values["goodput_rps"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("calibration", "evaluation"))
    args = parser.parse_args()
    main(args.root, args.phase)
