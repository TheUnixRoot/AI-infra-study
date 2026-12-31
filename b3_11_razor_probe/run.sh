#!/usr/bin/env bash
# B3.11 - RAZOR vs REAP en la poda 48/256 de Qwen4-35B-A3B, en CPU y sin guardar el 35B.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON_BIN:-python3}"
WORK="${WORK:-$SCRIPT_DIR/.work}"

for arg in "$@"; do
    case "$arg" in
        --smoke|--smoke-test) exec "$PY" -B "$SCRIPT_DIR/smoke.py" ;;
        -h|--help)
            echo "Uso: $0 [--smoke-test]"
            echo "  WORK=<directorio de trabajo, ~10 GB libres>  PYTHON_BIN=<python con las dependencias>"
            exit 0 ;;
        *) echo "Opcion desconocida: $arg" >&2; exit 2 ;;
    esac
done

"$PY" "$SCRIPT_DIR/data.py" --work "$WORK"
"$PY" "$SCRIPT_DIR/run.py" --work "$WORK"      # reanuda desde la ultima capa completa
"$PY" "$SCRIPT_DIR/analyze.py"
