"""Validate paired CUDA Graph runs and apply the predeclared screening criteria."""

import argparse
import json
import re
import statistics
from pathlib import Path

SCENARIOS = ("short", "mixed", "burst")
VARIANTS = ("default", "compact")


def read(path):
    return json.loads(path.read_text())


def med(values):
    return round(statistics.median(values), 4)


def read_results(root):
    startup = {}
    results = {}
    tags_seen = set()
    for variant in VARIANTS:
        boots = [root / f"r{rep}-{variant}" for rep in (1, 2)]
        boots_data = [read(boot / "startup.json") for boot in boots]
        startup[variant] = {
            name: {"values": [d[name] for d in boots_data], "median": med([d[name] for d in boots_data])}
            for name in ("ready_s", "capture_s", "capture_gib", "project_gpu_mib_after_ready", "kv_tokens")
        }
        load_times = []
        for boot in boots:
            log = (boot / "server.log").read_text(errors="replace")
            load_times.append(float(re.search(r"Loading weights took ([\d.]+) seconds", log)[1]))
        startup[variant]["weight_loading_s"] = {"values": load_times, "median": med(load_times)}
        startup[variant]["sizes"] = boots_data[0]["compilation_config"]["cudagraph_capture_sizes"]
        results[variant] = {}
        for scene in SCENARIOS:
            paths = [boot / scene for boot in boots]
            reports = [read(path / "summary.json") for path in paths]
            for rep, (path, report) in enumerate(zip(paths, reports), 1):
                assert report["scenario"] == scene and report["rep"] == rep
                trace = read(path / "trace.json")
                expected = read(root.parents[1] / f"results/qa-baseline/r{rep}-{scene}/trace.json")
                assert [(row["id"], row["arrival_s"]) for row in trace] == [
                    (row["id"], row["arrival_s"]) for row in expected
                ]
                tags = {row["cache_tag"] for row in trace}
                assert len(tags) == 1 and tags_seen.isdisjoint(tags)
                tags_seen.update(tags)
                assert report["server_mean_ms"]["queue"]["count"] == report["groups"]["all"]["success"]
            sums = [report["groups"] for report in reports]
            run = results[variant][scene] = {
                "sent": sum(x["all"]["n"] for x in sums),
                "success": sum(x["all"]["success"] for x in sums),
                "goodput": med([x["all"]["goodput_rps"] for x in sums]),
                "goodput_values": [x["all"]["goodput_rps"] for x in sums],
                "gpu_util_average_pct": med([r["gpu_util_pct"]["mean"] for r in reports]),
                "cache_hit_pct": [
                    round(100 * r["prefix_cache"]["hits"] / max(1, r["prefix_cache"]["queries"]), 2)
                    for r in reports
                ],
                "engine_prefill_mean_ms": med([r["server_mean_ms"]["prefill"]["mean_ms"] for r in reports]),
            }
            for kind in ("short", "long"):
                if kind not in sums[0]:
                    continue
                group = [report[kind] for report in sums]
                run[kind] = {
                    "slo_pass": sum(x["slo_pass"] for x in group),
                    "n": sum(x["n"] for x in group),
                    "p95_ttft_ms": med([x["ttft_ms"]["p95"] for x in group]),
                    "p95_tpot_ms": med([x["tpot_ms"]["p95"] for x in group]),
                    "p95_ttft_values_ms": [x["ttft_ms"]["p95"] for x in group],
                    "p95_tpot_values_ms": [x["tpot_ms"]["p95"] for x in group],
                }
    runs = [read(root / f"r{rep}-{variant}" / "startup.json") for variant in VARIANTS for rep in (1, 2)]
    variable_fields = {"cudagraph_capture_sizes", "max_capture_size"}
    keys = {key for run in runs for key in run["compilation_config"]} - variable_fields
    for key in keys:
        values = [run["compilation_config"].get(key) for run in runs]
        assert all(value == values[0] for value in values), (key, values)
    assert len(startup["default"]["sizes"]) == 67 and len(startup["compact"]["sizes"]) == 16
    return startup, results


def main(root):
    startup, results = read_results(root)
    base, candidate = (startup[name] for name in VARIANTS)
    ready_saving = 1 - candidate["ready_s"]["median"] / base["ready_s"]["median"]
    memory_saving = base["capture_gib"]["median"] - candidate["capture_gib"]["median"]
    startup_pass = ready_saving >= 0.15 or memory_saving >= 0.1
    guardrails = {}
    for scene in SCENARIOS:
        baseline, compact = (results[name][scene] for name in VARIANTS)
        ttft = compact["short"]["p95_ttft_ms"] / baseline["short"]["p95_ttft_ms"] - 1
        tpot = compact["short"]["p95_tpot_ms"] / baseline["short"]["p95_tpot_ms"] - 1
        goodput = compact["goodput"] / baseline["goodput"] - 1
        guardrails[scene] = {
            "short_ttft_change_pct": round(100*ttft, 3),
            "short_tpot_change_pct": round(100*tpot, 3),
            "goodput_change_pct": round(100*goodput, 3),
            "pass": ttft <= .1 and tpot <= .1 and goodput >= -.1
                    and compact["success"] == compact["sent"] and baseline["success"] == baseline["sent"],
        }
    report = {
        "startup": startup, "steady_state": results,
        "startup_ready_saving_pct": round(100*ready_saving, 3),
        "capture_memory_saving_gib": round(memory_saving, 3),
        "startup_pass": startup_pass, "guardrails": guardrails,
        "accepted": startup_pass and all(x["pass"] for x in guardrails.values()),
    }
    (root/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    for variant in VARIANTS:
        print(variant, startup[variant]["ready_s"], startup[variant]["capture_s"],
              startup[variant]["capture_gib"])
        for scene, group in results[variant].items():
            print(scene, group["short"]["p95_ttft_ms"], group["short"]["p95_tpot_ms"], group["goodput"])
    print("Guardrails", guardrails, "accepted", report["accepted"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root.resolve())
