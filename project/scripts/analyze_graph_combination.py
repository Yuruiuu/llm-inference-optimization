"""Check the paired two-by-two graph and gateway burst replay."""
import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path


def normalize(text):
    return Counter(word for word in re.findall(r"\w+", text.casefold()) if word not in {"a", "an", "the"})


def token_f1(row):
    words = normalize(row["response"])
    references = [normalize(answer) for answer in row["reference_answers"]]
    return max((2 * sum((words & ref).values()) / max(1, sum(words.values()) + sum(ref.values()))
                for ref in references), default=0)


def main(root):
    startup = {
        (rep, variant): json.loads((root / f"r{rep}-{variant}/startup.json").read_text())
        for rep in (1, 2) for variant in ("default", "compact")
    }
    configurations = [row["compilation_config"] for row in startup.values()]
    template = configurations[0]
    for config in configurations:
        assert all(config.get(key) == template.get(key) for key in config.keys() | template.keys()
                   if key != "cudagraph_capture_sizes")
    for (rep, variant), row in startup.items():
        sizes = row["compilation_config"]["cudagraph_capture_sizes"]
        assert max(sizes) == 512 and len(sizes) == (67 if variant == "default" else 16)
    results = {}
    for graph in ("default", "compact"):
        for route in ("direct", "gateway"):
            runs = [
                json.loads((root / f"r{rep}-{graph}/burst/{route}/summary.json").read_text())
                for rep in (1, 2)
            ]
            paths = [root / f"r{rep}-{graph}/burst/{route}/requests.jsonl" for rep in (1, 2)]
            rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
            assert len(rows) == 94 and all(row["ok"] for row in rows)
            if route == "gateway":
                assert all(row["gateway_prompt_tokens"] == row["billed_prompt_tokens"] for row in rows)
            assert all(run["server_mean_ms"]["queue"]["count"] == 47 for run in runs)
            groups = [run["groups"] for run in runs]
            assert all(group["all"]["n"] == group["all"]["success"] == 47 for group in groups)
            results[f"{graph}/{route}"] = {
                "short_ttft_p95_ms": statistics.median(group["short"]["ttft_ms"]["p95"] for group in groups),
                "long_ttft_p95_ms": statistics.median(group["long"]["ttft_ms"]["p95"] for group in groups),
                "goodput_rps": statistics.median(group["all"]["goodput_rps"] for group in groups),
                "success": sum(group["all"]["success"] for group in groups),
                "throughput_rps": statistics.median(run["throughput_rps"] for run in runs),
                "short_ttft_repetitions_ms": [group["short"]["ttft_ms"]["p95"] for group in groups],
                "long_ttft_repetitions_ms": [group["long"]["ttft_ms"]["p95"] for group in groups],
                "groups": {
                    kind: {
                        "slo_pass": sum(group[kind]["slo_pass"] for group in groups),
                        "n": sum(group[kind]["n"] for group in groups),
                        "tpot_p95_ms": statistics.median(group[kind]["tpot_ms"]["p95"] for group in groups),
                        "mean_output_tokens": statistics.mean(row["output_tokens"] for row in rows if row["kind"] == kind),
                        "reference_token_f1": statistics.mean(token_f1(row) for row in rows if row["kind"] == kind),
                        "max_gateway_queue_ms": max((row.get("gateway_queue_ms", 0) for row in rows if row["kind"] == kind), default=0),
                    }
                    for kind in ("short", "long")
                },
            }
    all_tags = set()
    for rep in (1, 2):
        traces = [
            json.loads((root / f"r{rep}-{variant}/burst/{mode}/trace.json").read_text())
            for variant in ("default", "compact")
            for mode in ("direct", "gateway")
        ]
        arrivals = [[(event["id"], event["arrival_s"]) for event in trace] for trace in traces]
        assert all(item == arrivals[0] for item in arrivals)
        source = json.loads((root.parents[1] / f"results/qa-baseline/r{rep}-burst/trace.json").read_text())
        assert arrivals[0] == [(event["id"], event["arrival_s"]) for event in source]
        for trace in traces:
            tags = {event["cache_tag"] for event in trace}
            assert len(tags) == 1 and all_tags.isdisjoint(tags)
            all_tags.update(tags)
    (root / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
