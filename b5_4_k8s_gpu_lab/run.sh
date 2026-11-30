#!/usr/bin/env bash
# ==============================================================================
# run.sh - Práctica B5.4: laboratorio local de Kubernetes GPU (kind + KWOK + Kueue + simulador DCGM)
#
#   ./run.sh --smoke-test   Validación OFFLINE (< 30 s, sin clúster ni Docker): py_compile, YAML, bash -n,
#                           exporter real + inyección de XID 79, tests del controlador (solución y plantilla).
#   ./run.sh                Lo mismo y, si el clúster kind del lab existe, una comprobación de su estado
#                           (nodos GPU, ClusterQueues, simulador) en artifacts/b5_4_cluster_check.json.
#
# El clúster se crea aparte con ./setup_cluster.sh (necesita ~3 GB libres donde Docker guarda sus datos).
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${SCRIPT_DIR}"

SMOKE_ONLY=0
for arg in "$@"; do
    case "${arg}" in
        --smoke|--smoke-test) SMOKE_ONLY=1 ;;
        -h|--help)
            sed -n '3,10p' "$0" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *) echo "[ERROR] Argumento no reconocido: ${arg} (usa --smoke-test o --help)" >&2; exit 2 ;;
    esac
done

# Temporales fuera del disco del sistema si estamos en el portátil Windows (AGENTS.md §5.5). Git Bash ya define TMP con el
# temporal de Windows (C:), así que se redirige si TMP falta o apunta a C:; respeta cualquier otro TMP.
if [[ -d /d/tmp ]] && [[ -z "${TMP:-}" || "${TMP}" =~ ^(/c/|[Cc]:) ]]; then
    mkdir -p /d/tmp/bootcamp && export TMP=/d/tmp/bootcamp TEMP=/d/tmp/bootcamp TMPDIR=/d/tmp/bootcamp
fi

# ------------------------------------------------------------------------------
# Python: PYTHON_BIN > venv de la raíz (.venv / .venv-linux) > python3 > python. Debe ser >= 3.10.
# ------------------------------------------------------------------------------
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
echo " [B5.4] Kubernetes GPU lab (kind + KWOK + Kueue + simulador DCGM)"
echo " Python: $("${PY}" --version 2>&1) | PyYAML: $("${PY}" -c 'import yaml; print(yaml.__version__)' 2>/dev/null || echo 'no (validador mínimo)')"
echo "======================================================================"

# ------------------------------------------------------------------------------
# 1. bash -n de todos los scripts del laboratorio
# ------------------------------------------------------------------------------
echo "[smoke] bash -n ..."
BASH_FILES=0
BASH_FAILED=""
while IFS= read -r -d '' f; do
    BASH_FILES=$((BASH_FILES + 1))
    if ! bash -n "${f}" 2>/dev/null; then
        BASH_FAILED="${BASH_FAILED:+${BASH_FAILED},}${f#./}"
        bash -n "${f}" || true
    fi
done < <(find . -name '*.sh' -not -path './artifacts/*' -print0)

# ------------------------------------------------------------------------------
# 2. Resto del smoke test (Python): py_compile, YAML, exporter + XID 79, tests
# ------------------------------------------------------------------------------
mkdir -p artifacts
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
SMOKE_RC=0
PYTHONDONTWRITEBYTECODE=1 "${PY}" tools/smoke.py --bash-files "${BASH_FILES}" --bash-failed "${BASH_FAILED}" || SMOKE_RC=$?

if [[ "${SMOKE_ONLY}" -eq 1 || "${SMOKE_RC}" -ne 0 ]]; then
    exit "${SMOKE_RC}"
fi

# ------------------------------------------------------------------------------
# 3. (Opcional) estado del clúster, si existe
# ------------------------------------------------------------------------------
CLUSTER_NAME="$(grep -E '^CLUSTER_NAME=' versions.env | cut -d= -f2)"
CTX="kind-${CLUSTER_NAME}"
if ! command -v kubectl >/dev/null 2>&1 || ! kubectl config get-contexts -o name 2>/dev/null | grep -qx "${CTX}"; then
    echo "[INFO] No hay contexto ${CTX}: el clúster no existe. Créalo con ./setup_cluster.sh (ver README)."
    exit 0
fi
if ! kubectl --context "${CTX}" get --raw /readyz >/dev/null 2>&1; then
    echo "[WARN] El contexto ${CTX} existe pero la API no responde (¿Docker parado?). Omito la comprobación."
    exit 0
fi
echo "[cluster] comprobando ${CTX} ..."
K="kubectl --context ${CTX}"
gpu_nodes="$(${K} get nodes -l type=kwok -o jsonpath='{range .items[*]}{.metadata.name}={.status.allocatable.nvidia\.com/gpu}{" "}{end}')"
ready_kwok="$(${K} get nodes -l type=kwok -o jsonpath='{range .items[*]}{.status.conditions[?(@.type=="Ready")].status}{" "}{end}' | tr ' ' '\n' | grep -c True || true)"
cqs="$(${K} get clusterqueues -o jsonpath='{range .items[*]}{.metadata.name}{" "}{end}' 2>/dev/null || true)"
sim_ready="$(${K} -n gpu-sim get deploy gpu-fault-simulator -o jsonpath='{.status.readyReplicas}' 2>/dev/null || true)"
"${PY}" - "${gpu_nodes}" "${ready_kwok}" "${cqs}" "${sim_ready:-0}" <<'EOF'
import json, sys
from datetime import datetime, timezone
nodes = dict(x.split("=", 1) for x in sys.argv[1].split() if "=" in x)
res = {
    "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "kwok_gpu_nodes": nodes,
    "kwok_nodes_ready": int(sys.argv[2] or 0),
    "total_gpus": sum(int(v or 0) for v in nodes.values()),
    "cluster_queues": sys.argv[3].split(),
    "simulator_ready_replicas": int(sys.argv[4] or 0),
}
res["ok"] = (len(nodes) == 8 and res["kwok_nodes_ready"] == 8 and res["total_gpus"] == 48
             and {"training-team", "inference-team"} <= set(res["cluster_queues"]) and res["simulator_ready_replicas"] >= 1)
open("artifacts/b5_4_cluster_check.json", "w", encoding="utf-8", newline="\n").write(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
sys.exit(0 if res["ok"] else 1)
EOF
