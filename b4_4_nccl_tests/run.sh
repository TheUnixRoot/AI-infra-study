#!/usr/bin/env bash
# B4.4 · nccl-tests. Convención del repo: ./run.sh --smoke-test (< 30 s, sin GPU) · ./run.sh (en la VM cloud).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--smoke-test" ]]; then
  mkdir -p "$HERE/artifacts"
  out="$(bash "$HERE/run_nccl_lab.sh" --dry-run 2>&1)" || true; echo "$out"
  ok=$(grep -c '^OK' <<<"$out" || true)
  printf '{"unit": "B4.4", "mode": "smoke-test (sin GPU)", "parser_tests_ok": %s, "date": "%s"}\n' \
    "$([[ $ok -ge 1 ]] && echo true || echo false)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$HERE/artifacts/b4_4_smoke.json"
  [[ $ok -ge 1 ]] || { echo "❌ smoke test: fallan los tests del parser"; exit 1; }
  echo "✅ smoke test OK → artifacts/b4_4_smoke.json"
else
  exec bash "$HERE/run_nccl_lab.sh" "$@"
fi
