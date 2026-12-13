#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-results/qa-baseline}"
mkdir -p "$out"
for item in '1 short mixed burst' '2 mixed burst short' '3 burst short mixed'; do
  read -r rep first second third <<< "$item"
  for scenario in "$first" "$second" "$third"; do
    .venv/bin/python scripts/replay_qa.py --rep "$rep" --scenario "$scenario" --cache-namespace "$out" --output "$out/r${rep}-${scenario}"
    sleep 2
  done
done
