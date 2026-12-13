#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
p="${PYTHON310:-python3.10}"
"$p" -c 'import platform,sys; assert sys.platform=="linux" and platform.machine()=="x86_64" and sys.version_info[:2]==(3,10), "Linux x86_64 and CPython 3.10 required"'
mkdir -p logs models cache results
"$p" -m venv .venv
if [[ -n "${WHEELHOUSE:-}" ]]; then
  local_lock=$(mktemp)
  trap 'rm -f "$local_lock"' EXIT
  sed -E 's|^triton @ [^ ]+ |triton==3.2.0 |' requirements-cu124-hashed.lock > "$local_lock"
  .venv/bin/python -m pip install --no-index --find-links "$WHEELHOUSE" --only-binary=:all: --require-hashes -r "$local_lock"
else
  .venv/bin/python -m pip install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r requirements-cu124-hashed.lock
fi
.venv/bin/python -m pip check
.venv/bin/python -c 'import torch, vllm._C; assert torch.version.cuda=="12.4" and torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
.venv/bin/python scripts/fetch_model.py "$@"
