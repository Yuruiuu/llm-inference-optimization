#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD/results/qa-profiler"
mkdir -p "$root/traces"
python=.venv/bin/python
url=http://127.0.0.1:8108
wait_exit() {
  local pid
  pid="$(cat logs/server.pid)"
  for ((attempt=0;attempt<30;attempt++)); do
    if ! ps -p "$pid" -o stat= | grep -qv '^Z'; then return 0; fi
    sleep 1
  done
  return 1
}
wait_ready() {
  local pid
  pid="$(cat logs/server.pid)"
  for ((attempt=0;attempt<120;attempt++)); do
    if curl -fsS --max-time 2 "$url/health" >/dev/null 2>&1; then return 0; fi
    if ! ps -p "$pid" -o stat= | grep -qv '^Z'; then tail -30 logs/server.log; return 1; fi
    sleep 3
  done
  tail -20 logs/server.log
  return 1
}
restore() {
  status=$?
  trap - EXIT
  if [[ -L logs/server.log ]] && [[ "$(readlink logs/server.log)" != "$baseline_log" ]]; then
    cp -L logs/server.log "$root/server-profile.log"
  fi
  "$python" scripts/service.py stop
  wait_exit
  "$python" scripts/service.py start
  wait_ready
  "$python" scripts/service.py status
  exit "$status"
}
test -s results/qa-baseline/overview.json
baseline_log="$(readlink logs/server.log)"
cp environment/launch.json results/qa-baseline/launch.json
cp -L logs/server.log results/qa-baseline/server.log
"$python" scripts/service.py stop
trap restore EXIT
wait_exit
VLLM_TORCH_PROFILER_DIR="$root/traces" "$python" scripts/service.py start
wait_ready
python3 - <<'PY'
from pathlib import Path
import hashlib, json
out = Path('results/qa-profiler')
trace = json.loads(Path('results/qa-baseline/r1-burst/trace.json').read_text())
bunch = [r for r in trace if 2.9 <= r['arrival_s'] < 4.7]
for event in bunch:
    event['arrival_s'] -= 2.9
    event['arrival_s'] = round(event['arrival_s'], 5)
    event['cache_tag'] = hashlib.sha256(b'profile-first-burst').hexdigest()[:16]
(out/'profile-trace.json').write_text(json.dumps(bunch,indent=2))
PY
cp environment/launch.json "$root/launch.json"
curl -fsS --max-time 30 -X POST "$url/start_profile"
set +e
"$python" scripts/replay_qa.py --scenario burst --trace "$root/profile-trace.json" --output "$root/sample"
code=$?
curl -fsS --max-time 90 -X POST "$url/stop_profile"
profile_code=$?
set -e
if (( code != 0 || profile_code != 0 )); then exit 1; fi
find "$root/traces" -type f -name '*.gz' -size +0c | grep .
