#!/usr/bin/env bash
# B3.10: pruebas offline del arnés de Exp002 (CPU, sin descargar nada). Las fases con el profesor real se lanzan con lab.py (ver README).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON_BIN:-python3}"
case "${1:---smoke-test}" in
  --smoke-test) CUDA_VISIBLE_DEVICES=-1 PYTHONUTF8=1 "$PY" -m unittest b3_10_prelude_merge/test_lab.py b3_10_prelude_merge/test_lowmem.py ;;
  *) echo "uso: $0 [--smoke-test]" >&2; exit 2 ;;
esac
