"""Compare paired QA outputs against checked-in references without a model judge."""
import argparse
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

KINDS = ("short", "long")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def index(path):
    rows = read_jsonl(path)
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate request ID in {path}")
    return result


def words(text):
    return re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold())


def normalized(text):
    return " ".join(words(text))


def score(response, references):
    output = words(response)
    output_counts = Counter(output)
    contained, f1 = False, 0.0
    for reference in references:
        tokens = words(reference)
        if not tokens:
            continue
        contained |= any(output[i:i + len(tokens)] == tokens
                         for i in range(len(output) - len(tokens) + 1))
        common = sum((output_counts & Counter(tokens)).values())
        f1 = max(f1, 2 * common / (len(output) + len(tokens)))
    return contained, f1


def measure(row, item):
    if row["kind"] != item["kind"] or row["reference_answers"] != item["reference_answers"]:
        raise ValueError(f"Workload mismatch for {row['id']}")
    if not row["ok"] or not row.get("response", "").strip():
        raise ValueError(f"Failed or empty response for {row['id']}")
    contains, f1 = score(row["response"], item["reference_answers"])
    return {"contains": contains, "f1": f1, "finish": row["finish_reason"],
            "tokens": row["output_tokens"], "text": row["response"]}


def compare(root, pairs, workload):
    records = []
    for base_file, variant_file in pairs:
        base = index(root / base_file)
        variant = index(root / variant_file)
        traces = [json.loads((root / path.parent / "trace.json").read_text())
                  for path in (base_file, variant_file)]
        arrivals = [[(event["id"], event["arrival_s"]) for event in trace] for trace in traces]
        if arrivals[0] != arrivals[1] or set(base) != set(variant) or set(base) != {x[0] for x in arrivals[0]}:
            raise ValueError(f"Mismatched paired arrivals or request IDs in {variant_file}")
        for key, left in base.items():
            item = workload[key]
            first, second = measure(left, item), measure(variant[key], item)
            records.append({
                "id": key, "kind": item["kind"], "base_file": base_file.as_posix(),
                "variant_file": variant_file.as_posix(), "base": first, "variant": second,
                "equal": normalized(first["text"]) == normalized(second["text"]),
                "raw_equal": first["text"] == second["text"],
            })
    return records


def summarize(records):
    return {
        "pairs": len(records),
        "unique_questions": len({r["id"] for r in records}),
        "raw_equal": sum(r["raw_equal"] for r in records),
        "normalized_equal": sum(r["equal"] for r in records),
        "reference_contained": {side: sum(r[side]["contains"] for r in records)
                                for side in ("base", "variant")},
        "containment_transition": {
            "lost": sum(r["base"]["contains"] and not r["variant"]["contains"] for r in records),
            "gained": sum(r["variant"]["contains"] and not r["base"]["contains"] for r in records),
        },
        "mean_max_token_f1": {side: round(statistics.mean(r[side]["f1"] for r in records), 5)
                              for side in ("base", "variant")},
        "length_stops": {side: sum(r[side]["finish"] == "length" for r in records)
                         for side in ("base", "variant")},
        "median_output_tokens": {side: statistics.median(r[side]["tokens"] for r in records)
                                 for side in ("base", "variant")},
    }


def pair_paths():
    gateway = Path("results/qa-gateway/evaluation")
    graph = Path("results/qa-graph-20261211")
    combo = Path("results/qa-graph-combination-20261211")
    filename = "requests.jsonl"
    cases = ("short", "mixed", "burst")
    return {
        "gateway_length2_vs_fifo": [(gateway / f"r{i}-{case}" / "fifo" / filename,
                                      gateway / f"r{i}-{case}" / "length2" / filename)
                                     for i in (1, 2, 3) for case in cases],
        "graph_compact_vs_default": [(graph / f"r{i}-default" / case / filename,
                                      graph / f"r{i}-compact" / case / filename)
                                     for i in (1, 2) for case in cases],
        "burst_combo_vs_native": [(combo / f"r{i}-default" / "burst/direct" / filename,
                                   combo / f"r{i}-compact" / "burst/gateway" / filename)
                                  for i in (1, 2)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workload = index(args.root / "data/qa/requests.jsonl")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    with (args.output / "paired-outputs.jsonl").open("w") as file:
        for study, pairs in pair_paths().items():
            by_kind = defaultdict(list)
            for record in compare(args.root, pairs, workload):
                by_kind[record["kind"]].append(record)
                file.write(json.dumps({"study": study, **record}, ensure_ascii=False) + "\n")
            summary[study] = {kind: summarize(by_kind[kind]) for kind in KINDS}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
