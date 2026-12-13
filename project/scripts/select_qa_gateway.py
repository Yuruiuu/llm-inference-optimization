"""Select the long-request admission cap using calibration results."""
import argparse
import json
from pathlib import Path


def select(root):
    results = json.loads((root / "calibration-summary.json").read_text())
    fifo_ttft = results["fifo"]["short"]["ttft_p95_ms"]
    eligible = {}
    for name, candidate in results.items():
        if not name.startswith("length"):
            continue
        all_succeed = all(candidate[kind]["success"] == candidate[kind]["n"]
                          for kind in ("short", "long"))
        if all_succeed and candidate["short"]["ttft_p95_ms"] <= 0.75 * fifo_ttft:
            eligible[name] = candidate
    if not eligible:
        raise SystemExit("No eligible long-request cap")
    def rank(name):
        candidate = eligible[name]
        return (candidate["goodput_rps"], -candidate["long"]["ttft_p95_ms"],
                -candidate["short"]["ttft_p95_ms"])
    name = max(eligible, key=rank)
    selection = {
        "variant": name,
        "long_limit": int(name.removeprefix("length")),
        "filter": "All requests succeed and short TTFT p95 improves at least 25% versus FIFO",
        "rank": "Largest total goodput, then lower long and short TTFT p95",
    }
    (root / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(selection["long_limit"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    select(parser.parse_args().root)
