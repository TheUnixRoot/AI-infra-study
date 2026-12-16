#!/usr/bin/env bash
# B3.5 · Escalera de ablación Qwen4. Runner idempotente.
#   ./run.sh --smoke-test   tests offline + manifiesto + gates (< 30 s, CPU pura; no escribe en artifacts/)
#   ./run.sh --check        manifiesto en modo --strict (revisiones fijadas y licencias verificadas): obligatorio antes de descargar
#   ./run.sh --ple-sizes    tabla de unidades del barrido PLE (base por cabeza → filas → GB BF16)
# Las fases que miden (Mes 0 en adelante) se lanzan paso a paso según HANDOFF_LOCAL.md y PLAN.md; este runner no fabrica datos.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON_BIN:-python3}"
case "${1:-}" in
  --smoke-test)
    (cd .. && "$PY" -m unittest tests.test_b3_5_ladder)
    "$PY" scripts/check_manifest.py
    "$PY" scripts/eval_gates.py --validate
    "$PY" -m ladder.ple_layout
    echo "SMOKE OK"
    ;;
  --check)
    "$PY" scripts/check_manifest.py --strict
    "$PY" scripts/eval_gates.py --validate
    ;;
  --ple-sizes)
    "$PY" -m ladder.ple_layout
    ;;
  *)
    sed -n '2,6p' "$0"
    exit 2
    ;;
esac
