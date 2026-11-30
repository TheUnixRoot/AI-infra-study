#!/usr/bin/env bash
# ==============================================================================
# run.sh - Práctica B5.6: plataforma ML self-service (API + SDK + LocalExecutor + DDP con checkpoint/resume)
#
#   ./run.sh --smoke-test   (< 30 s) py_compile, YAML, tests contra la SOLUCIÓN (incluye un e2e real: 2 procesos DDP
#                           gloo en CPU, fallo de infraestructura, reintento y reanudación desde checkpoint) y contra la
#                           PLANTILLA (solo deben fallar los TODO). Escribe ../artifacts/b5_6_smoke.json
#   ./run.sh [--full]       Lo mismo + torchrun --max-restarts=1 (con fallo y limpio) + Ray Train FailureConfig si Ray
#                           está instalado (unos minutos). Escribe ../artifacts/b5_6_full.json
#
# No necesita GPU, Docker ni clúster. Flyte y k8s/ no se ejecutan (ver README).
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${SCRIPT_DIR}"

MODE=full
for arg in "$@"; do
    case "${arg}" in
        --smoke|--smoke-test) MODE=smoke ;;
        --full) MODE=full ;;
        -h|--help) sed -n '3,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "[ERROR] Argumento no reconocido: ${arg} (usa --smoke-test, --full o --help)" >&2; exit 2 ;;
    esac
done

# Temporales fuera del disco del sistema en el portátil Windows (AGENTS.md §5). Git Bash ya define TMP con el temporal
# de Windows (C:), así que se redirige si TMP falta o apunta a C:. Respeta cualquier otro TMP. Afecta a tempfile, a
# torchelastic y a la sesión de Ray, que de otro modo escriben en C:\Users\...\AppData\Local\Temp.
if [[ -d /d/tmp ]] && [[ -z "${TMP:-}" || "${TMP}" =~ ^(/c/|[Cc]:) ]]; then
    mkdir -p /d/tmp/bootcamp
    export TMP=D:/tmp/bootcamp TEMP=D:/tmp/bootcamp TMPDIR=D:/tmp/bootcamp
fi
echo " TMP=${TMP:-<sin definir>}"

pick_python() {
    local c
    for c in "${PYTHON_BIN:-}" "${ROOT_DIR}/.venv/Scripts/python.exe" "${ROOT_DIR}/.venv/bin/python" \
             "${ROOT_DIR}/.venv-linux/bin/python" python3 python; do
        [[ -n "${c}" ]] || continue
        if command -v "${c}" >/dev/null 2>&1 || [[ -x "${c}" ]]; then
            if "${c}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
                echo "${c}"; return 0
            fi
        fi
    done
    return 1
}
PY="$(pick_python)" || { echo "[ERROR] Necesito Python >= 3.10 (define PYTHON_BIN o crea .venv en la raíz)." >&2; exit 1; }

echo "======================================================================"
echo " [B5.6] Plataforma ML self-service (modo: ${MODE})"
echo " Python: $("${PY}" --version 2>&1)"
echo "======================================================================"

for f in run.sh; do bash -n "${f}" || { echo "[ERROR] bash -n ${f}" >&2; exit 1; }; done

export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
if [[ "${MODE}" == "smoke" ]]; then
    exec "${PY}" tools/smoke.py
fi
exec "${PY}" tools/smoke.py --full
