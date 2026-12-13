#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
phase="${1:?calibrate or evaluate}"
root="${2:-results/qa-gateway}"
mkdir -p "$root/logs"
launcher=.venv/bin/python
pids=()
cleanup() {
  if (( ${#pids[@]} )); then
    kill -TERM "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
start() {
  local name="$1" policy="$2" port="$3" limit="$4"
  "$launcher" scripts/qa_gateway.py --policy "$policy" --port "$port" --capacity 8 \
    --long-limit "$limit" --long-threshold 1024 --aging-s 0.75 > "$root/logs/$name.log" 2>&1 &
  local pid=$!
  pids+=("$pid")
  for ((attempt=0;attempt<50;attempt++)); do
    kill -0 "$pid"
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then return; fi
    sleep 1
  done
  echo "Gateway $name did not become healthy" >&2
  exit 1
}
declare -A ports=([direct]=8108 [fifo]=8118 [length1]=8119 [length2]=8120 [length3]=8121)
replay() {
  local label="$1" trace="$2" scenario="$3" rep="$4" output="$5"
  "$launcher" scripts/replay_qa.py --scenario "$scenario" --rep "$rep" --trace "$trace" \
    --base-url "http://127.0.0.1:${ports[$label]}" --retag --cache-namespace "restart-20261209:$output" --output "$output"
  sleep 1
}
start fifo fifo 8118 8
if [[ "$phase" == calibrate ]]; then
  start length1 length 8119 1
  start length2 length 8120 2
  start length3 length 8121 3
  for label in direct fifo length1 length2 length3; do
    replay "$label" "$root/calibration/trace.json" burst 1 "$root/calibration/$label"
  done
elif [[ "$phase" == evaluate ]]; then
  limit="${3:?selected long limit}"
  length="length$limit"
  start "$length" length "${ports[$length]}" "$limit"
  for rep in 1 2 3; do
    case "$rep" in
      1) order=(direct fifo "$length"); scenarios=(short mixed burst);;
      2) order=(fifo "$length" direct); scenarios=(mixed burst short);;
      3) order=("$length" direct fifo); scenarios=(burst short mixed);;
    esac
    for scenario in "${scenarios[@]}"; do
      trace="results/qa-baseline/r$rep-$scenario/trace.json"
      for label in "${order[@]}"; do
        replay "$label" "$trace" "$scenario" "$rep" "$root/evaluation/r$rep-$scenario/$label"
      done
    done
  done
else
  echo "Unknown phase: $phase" >&2
  exit 2
fi
