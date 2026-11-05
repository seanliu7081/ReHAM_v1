#!/usr/bin/env bash
set -euo pipefail
package_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
github_cli="${GH_BIN:-gh}"
repository="seanliu7081/agent-speedup-v2-obstacle-harness-100mm"
expected_origin="https://github.com/$repository.git"
actual_origin="$(git -C "$package_root" remote get-url origin)"
actual_push_origin="$(git -C "$package_root" remote get-url --push --all origin)"
if [[ "$actual_origin" != "$expected_origin" || "$actual_push_origin" != "$expected_origin" ]]; then
  printf 'Refusing to push: origin must be %s\n' "$expected_origin" >&2
  exit 2
fi
"$github_cli" auth status --hostname github.com >/dev/null
if ! "$github_cli" repo view "$repository" --json name >/dev/null 2>&1; then
  "$github_cli" repo create "$repository" --public \
    --description 'Standalone Agent SpeedUp v2 obstacle-map harness with 100 mm transit and reproducible T04 validation'
fi
export GH_BIN="$github_cli"
git -C "$package_root" \
  -c credential.https://github.com.helper= \
  -c 'credential.https://github.com.helper=!f() { "$GH_BIN" auth git-credential "$@"; }; f' \
  push -u origin main
"$github_cli" repo view "$repository" --json url --jq .url
