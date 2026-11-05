#!/usr/bin/env bash
set -euo pipefail
SPEEDUP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SPEEDUP_INTERPRETER="${SPEEDUP_PYTHON:-${SPEEDUP_ROOT}/.venv/bin/python}"
if [[ ! -x "$SPEEDUP_INTERPRETER" ]]; then
  echo "Run ./setup.sh first." >&2
  exit 2
fi
export PYTHONPATH="${SPEEDUP_ROOT}/src"
export PYTHONDONTWRITEBYTECODE=1
exec "$SPEEDUP_INTERPRETER" "${SPEEDUP_ROOT}/scripts/chatgpt_plan_login.py" "$@"
