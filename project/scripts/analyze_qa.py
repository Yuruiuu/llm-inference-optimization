"""Aggregate the baseline runs and check that their paired arrivals are comparable."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def median(values):
    return round(statistics.median(values), 3) if values else None


def analyze(root):
    groups = defaultdict(list)
    paired = defaultdict(dict)
    tags_seen = set()
    all_rows = []
    preemptions = {}
    for path in sorted(root.glob("r*-*/summary.json")):
        report = json.loads(path.read_text())
        trace = json.loads((path.parent / "trace.json").read_text())
        rows = [json.loads(line) for line in (path.parent / "requests.jsonl").read_text().splitlines()]
        assert len(trace) == len(rows)
        assert [event["id"] for event in trace] == [row["id"] for row in rows]
        assert all(abs(e["arrival_s"]-r["scheduled_s"])<0.0001 for e,r in zip(trace,rows))
        tags = {item["cache_tag"] for item in trace}
        assert len(tags) == 1 and not (tags_seen & tags)
        tags_seen.update(tags)
        kind = report["scenario"]
        all_rows.extend(rows)
        metrics = json.loads((path.parent / "metrics.json").read_text())
        preemptions[path.parent.name] = metrics["after"].get("num_preemptions_total", 0) - metrics["before"].get("num_preemptions_total", 0)
        assert report["server_mean_ms"]["queue"]["count"] == sum(row["ok"] for row in rows)
        paired[report["rep"]][kind] = (trace, rows)
        groups[kind].append(report)
    assert set(groups) == {"short", "mixed", "burst"}
    assert set(paired) == {1, 2, 3}

    effects = []
    for rep, trials in sorted(paired.items()):
        assert set(trials) == {"short", "mixed", "burst"}
        traces_short = [[(e["id"], e["arrival_s"]) for e in trace if e["id"].startswith("short-")]
                        for trace, rows in trials.values()]
        assert all(trace == traces_short[0] for trace in traces_short)
        assert {e["id"] for e in trials["mixed"][0] if e["id"].startswith("long-")} == {
            e["id"] for e in trials["burst"][0] if e["id"].startswith("long-")
        }
        base = {r["id"]:r for r in trials["short"][1] if r["ok"]}
        burst = [r for r in trials["burst"][1] if r["kind"]=="short" and r["ok"] and r["id"] in base]
        near = [r for r in burst if any(0 <= r["scheduled_s"]-t < 1 for t in (3,9,15))]
        away = [r for r in burst if r not in near]
        delta = lambda rows: [r["ttft_ms"]-base[r["id"]]["ttft_ms"] for r in rows]
        effects.append({"rep":rep,"near_n":len(near),"near_ttft_delta_ms":median(delta(near)),
                        "away_n":len(away),"away_ttft_delta_ms":median(delta(away))})

    merged = {}
    for name, runs in groups.items():
        out = {"runs":len(runs),
               "throughput_rps":median([r["throughput_rps"] for r in runs]),
               "goodput_rps":median([r["groups"]["all"]["goodput_rps"] for r in runs]),
               "server_mean_ms":{k:median([r["server_mean_ms"][k]["mean_ms"] for r in runs
                                          if r["server_mean_ms"][k]["mean_ms"] is not None])
                                 for k in ("queue","prefill","decode")},
               "queue_peak":max(r["max_gauges"]["num_requests_waiting"] for r in runs),
               "kv_peak_pct":round(100*max(r["max_gauges"]["gpu_cache_usage_perc"] for r in runs),2),
               "gpu_mean_pct":median([r["gpu_util_pct"]["mean"] for r in runs]),
               "cache_hit_pct":[round(100*r["prefix_cache"]["hits"]/max(1,r["prefix_cache"]["queries"]),2) for r in runs]}
        for kind in ("all","short","long"):
            scores = [r["groups"][kind] for r in runs if kind in r["groups"]]
            if not scores:
                continue
            out[kind] = {
                key:sum(p[key] for p in scores) for key in ("n","success","slo_pass")
            }
            out[kind].update({
                "ttft_p95_ms":median([p["ttft_ms"]["p95"] for p in scores]),
                "ttft_p95_repetitions_ms":[p["ttft_ms"]["p95"] for p in scores],
                "tpot_p95_ms":median([p["tpot_ms"]["p95"] for p in scores]),
            })
        merged[name]=out
    diagnostic = {"aggregation":"Median of three per-run values unless stated. Request counts are summed.",
                  "scenarios":merged, "paired_burst_effect":effects,
                  "client_dispatch_p95_max_ms":max(r["groups"]["all"]["dispatch_lag_p95_ms"] for runs in groups.values() for r in runs),
                  "preemptions":preemptions,
                  "total_requests": len(all_rows), "successful_requests":sum(row["ok"] for row in all_rows)}
    (root/"overview.json").write_text(json.dumps(diagnostic,indent=2)+"\n")
    print(json.dumps(diagnostic,indent=2))

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    analyze(parser.parse_args().results)
