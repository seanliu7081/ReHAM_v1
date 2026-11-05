#!/usr/bin/env bash
set -euo pipefail
SPEEDUP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SPEEDUP_INTERPRETER="${SPEEDUP_PYTHON:-${SPEEDUP_ROOT}/.venv/bin/python}"
if [[ ! -x "$SPEEDUP_INTERPRETER" ]]; then
  echo "Controller environment missing. Run: bash \"${SPEEDUP_ROOT}/setup.sh\"" >&2
  exit 2
fi
export PYTHONPATH="${SPEEDUP_ROOT}/src"
export PYTHONDONTWRITEBYTECODE=1
export GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M=0.10
exec "$SPEEDUP_INTERPRETER" "${SPEEDUP_ROOT}/scripts/launch.py" "$@"
