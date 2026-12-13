"""Align evaluation answers by request ID and audit lexical reference matches."""
import argparse
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from analyze_admission_study import read, rows


def words(text):
    return re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold())


def compare(row):
    text = words(row["response"])
    counter = Counter(text)
    best = 0
    contained = False
    for ref in row["reference_answers"]:
        expected = words(ref)
        if not expected:
            continue
        contained |= any(text[i:i + len(expected)] == expected
                         for i in range(len(text) - len(expected) + 1))
        best = max(best, 2 * sum((counter & Counter(expected)).values())
                   / (len(text) + len(expected)))
    return contained, best


def aggregate(pairs):
    changes = {"lost": 0, "gained": 0}
    left_scores, right_scores = [], []
    for baseline, variant in pairs:
        left, left_f1 = compare(baseline)
        right, right_f1 = compare(variant)
        changes["lost"] += left and not right
        changes["gained"] += right and not left
        left_scores.append(left_f1)
        right_scores.append(right_f1)
    return {
        "pairs": len(pairs),
        "text_equal": sum(a["response"] == b["response"] for a, b in pairs),
        "containment_transitions": changes,
        "token_f1_length": round(statistics.mean(left_scores), 5),
        "token_f1_variant": round(statistics.mean(right_scores), 5),
        "length_stops_length": sum(a["finish_reason"] == "length" for a, _ in pairs),
        "length_stops_variant": sum(b["finish_reason"] == "length" for _, b in pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    config = read(root / "design.json")["config"]
    by_variant = defaultdict(lambda: defaultdict(list))
    for rep in config["evaluation_repetitions"]:
        for scene in config["scenarios"]:
            base = root / "evaluation" / f"r{rep}-{scene}"
            baseline = {row["id"]: row for row in rows(base / "length/requests.jsonl")}
            for label in ("budget", "adaptive"):
                matched = {row["id"]: row for row in rows(base / label / "requests.jsonl")}
                assert baseline.keys() == matched.keys()
                for key, row in matched.items():
                    original = baseline[key]
                    assert row["reference_answers"] == original["reference_answers"]
                    assert row["ok"] and original["ok"]
                    by_variant[label][row["kind"]].append((original, row))
    scores = {label: {kind: aggregate(group) for kind, group in kinds.items()}
              for label, kinds in by_variant.items()}
    (root / "output-check.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
