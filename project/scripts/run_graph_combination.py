"""Replay the burst trace under both graph configurations with and without the gateway."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import run_graph_study as graph

GATEWAY_URL = "http://127.0.0.1:8120"
DIRECT_REPLAY = graph.replay


def replay_both(out, scenario, rep, trace, tag):
    command = [
        sys.executable, "scripts/qa_gateway.py", "--policy", "length", "--port", "8120",
        "--capacity", "8", "--long-limit", "2", "--long-threshold", "1024", "--aging-s", "0.75",
    ]
    out.mkdir(parents=True)
    with (out / "gateway.log").open("w") as log:
        gateway = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        for _ in range(80):
            if gateway.poll() is not None:
                raise RuntimeError("Gateway exited during startup")
            try:
                with urlopen(GATEWAY_URL + "/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("Gateway did not become ready")
        order = ("direct", "gateway") if rep == 1 else ("gateway", "direct")
        native_url = graph.URL
        try:
            for variant in order:
                graph.URL = GATEWAY_URL if variant == "gateway" else native_url
                DIRECT_REPLAY(out / variant, scenario, rep, trace, f"{tag}/{variant}")
        finally:
            graph.URL = native_url
    finally:
        graph.stop(gateway)


def run(study, out, resume=False):
    report = json.loads((study / "summary.json").read_text())
    if not report["accepted"]:
        raise SystemExit("Capture configuration did not pass the predeclared criteria.")
    graph.replay = replay_both
    graph.main(out, scenarios_by_rep={1: ("burst",), 2: ("burst",)}, profile=False, resume=resume)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.study, args.output, args.resume)
