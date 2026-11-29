#!/usr/bin/env bash
# ==============================================================================
# setup_cluster.sh - Crea (o completa) el clúster local del laboratorio B5.4. Idempotente: se puede relanzar.
#
#   kind (1 control-plane + 1 worker) -> KWOK + 8 nodos GPU falsos -> Kueue (+ waitForPodsReady)
#   -> colas/flavors/prioridades -> simulador DCGM -> Prometheus + Grafana
#
# Uso: ./setup_cluster.sh [--skip-monitoring] [--force-low-disk] [-h]
#   --skip-monitoring   no despliega Prometheus/Grafana (ahorra ~0,6 GB de imágenes y ~0,5 GB de RAM)
#   --force-low-disk    continúa aunque haya < MIN_FREE_GB libres donde Docker guarda sus datos (NO recomendado)
#
# Variables: DOCKER_DATA_PATH=<ruta> fuerza dónde medir el espacio libre (p. ej. /c en Git Bash con Docker Desktop).
# Versiones fijadas en versions.env. Requisitos: docker (en marcha), kind, kubectl.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

SKIP_MONITORING=0
FORCE_LOW_DISK=0
for arg in "$@"; do
    case "${arg}" in
        --skip-monitoring) SKIP_MONITORING=1 ;;
        --force-low-disk) FORCE_LOW_DISK=1 ;;
        -h|--help) sed -n '3,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "[ERROR] Argumento no reconocido: ${arg}" >&2; exit 2 ;;
    esac
done

info() { echo "[setup] $*"; }
warn() { echo "[WARN]  $*" >&2; }
die()  { echo "[ERROR] $*" >&2; exit 1; }

# --- versiones -----------------------------------------------------------------
[[ -f versions.env ]] || die "falta versions.env"
while IFS='=' read -r key value; do
    [[ -z "${key}" || "${key}" == \#* ]] && continue
    printf -v "${key}" '%s' "${value}"
done < versions.env
CTX="kind-${CLUSTER_NAME}"
K=(kubectl --context "${CTX}")
KWOK_URL="https://github.com/kubernetes-sigs/kwok/releases/download/${KWOK_VERSION}"
KUEUE_URL="https://github.com/kubernetes-sigs/kueue/releases/download/${KUEUE_VERSION}/manifests.yaml"

# --- 1. requisitos -------------------------------------------------------------
info "1/8 Comprobando requisitos"
for cmd in docker kind kubectl; do
    command -v "${cmd}" >/dev/null 2>&1 || die "'${cmd}' no está en el PATH. kind: https://kind.sigs.k8s.io/docs/user/quick-start/#installation · kubectl: https://kubernetes.io/docs/tasks/tools/"
done
docker info >/dev/null 2>&1 || die "Docker no responde. Arranca Docker Desktop / el daemon y vuelve a intentarlo."
kind_v="$(kind version 2>/dev/null | awk '{print $2}')"
[[ "${kind_v}" == "${KIND_VERSION}" ]] || warn "kind ${kind_v:-?} instalado; el lab está fijado y probado en la documentación con ${KIND_VERSION} (la imagen de nodo va por digest)."
info "    docker OK · kind ${kind_v:-?} · $(kubectl version --client 2>/dev/null | head -1)"

# --- 2. espacio en disco donde Docker guarda los datos -------------------------
info "2/8 Comprobando espacio libre para las imágenes (mínimo ${MIN_FREE_GB} GB)"
docker_data_path() {
    if [[ -n "${DOCKER_DATA_PATH:-}" ]]; then echo "${DOCKER_DATA_PATH}"; return; fi
    local os root
    os="$(docker info --format '{{.OperatingSystem}}' 2>/dev/null || true)"
    root="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || true)"
    if [[ "${os}" == *"Docker Desktop"* ]]; then
        # Docker Desktop guarda las imágenes en un disco virtual (WSL2/VM) que vive en el disco del sistema del host.
        case "$(uname -s)" in
            MINGW*|MSYS*|CYGWIN*) echo "/c" ;;
            Linux) if grep -qi microsoft /proc/version 2>/dev/null; then echo "/mnt/c"; else echo "${HOME}"; fi ;;
            *) echo "${HOME}" ;;
        esac
    elif [[ -n "${root}" && -d "${root}" ]]; then
        echo "${root}"
    else
        echo "/"
    fi
}
DATA_PATH="$(docker_data_path)"
free_kb="$(df -Pk "${DATA_PATH}" 2>/dev/null | awk 'NR==2 {print $4}')"
if [[ -z "${free_kb}" ]]; then
    warn "no pude medir el espacio libre de ${DATA_PATH}; define DOCKER_DATA_PATH. Continúo."
else
    free_mb=$((free_kb / 1024))
    info "    ${DATA_PATH}: ${free_mb} MB libres"
    if (( free_kb < MIN_FREE_GB * 1024 * 1024 )); then
        warn "quedan ${free_mb} MB en ${DATA_PATH} (< ${MIN_FREE_GB} GB). Las imágenes del lab (nodo kind ~1 GB, Grafana ~0,5 GB,"
        warn "Prometheus ~0,1 GB, Python, Kueue, KWOK) pueden llenar el disco y dejar Docker inservible."
        [[ "${FORCE_LOW_DISK}" -eq 1 ]] || die "abortado por falta de espacio. Libera espacio o relanza con --force-low-disk (bajo tu responsabilidad)."
    fi
fi

# --- 3. clúster kind -----------------------------------------------------------
info "3/8 Clúster kind '${CLUSTER_NAME}'"
if kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
    info "    ya existe: lo reutilizo"
else
    kind create cluster --config kind/kind-config.yaml --name "${CLUSTER_NAME}" --wait 120s
fi
"${K[@]}" get --raw /readyz >/dev/null || die "la API del clúster no responde (contexto ${CTX})"

retry() {  # retry <intentos> <segundos> <comando...>  (webhooks recién arrancados, CRDs aún no establecidos)
    local n="$1" s="$2"; shift 2
    local i
    for ((i = 1; i <= n; i++)); do
        if "$@"; then return 0; fi
        warn "intento ${i}/${n} fallido; reintento en ${s}s"
        sleep "${s}"
    done
    return 1
}

# --- 4. KWOK + nodos GPU falsos -----------------------------------------------
info "4/8 KWOK ${KWOK_VERSION} y 8 nodos GPU simulados"
"${K[@]}" apply -f "${KWOK_URL}/kwok.yaml"
"${K[@]}" -n kube-system rollout status deploy/kwok-controller --timeout=180s
retry 10 3 "${K[@]}" apply -f "${KWOK_URL}/stage-fast.yaml"
# El Stage oficial "pod-complete" completaría al instante cualquier pod de Job: lo sustituye el nuestro (con duración).
"${K[@]}" delete stage pod-complete --ignore-not-found
"${K[@]}" apply -f kwok/stage-pod-complete-after-duration.yaml
"${K[@]}" apply -f kwok/nodes-gpu.yaml
"${K[@]}" wait --for=condition=Ready node -l type=kwok --timeout=120s

# --- 5. Kueue ------------------------------------------------------------------
info "5/8 Kueue ${KUEUE_VERSION}"
"${K[@]}" apply --server-side -f "${KUEUE_URL}"
"${K[@]}" apply --server-side --force-conflicts -f kueue/kueue-manager-config.yaml
"${K[@]}" -n kueue-system rollout restart deploy/kueue-controller-manager
"${K[@]}" -n kueue-system rollout status deploy/kueue-controller-manager --timeout=300s

info "6/8 Flavors, prioridades, cohorte, ClusterQueues y LocalQueues"
apply_queues() {
    "${K[@]}" apply -f kueue/00-namespaces.yaml -f kueue/10-resource-flavors.yaml -f kueue/20-priority-classes.yaml \
        -f kueue/30-cluster-queues.yaml -f kueue/40-local-queues.yaml
}
retry 30 5 apply_queues || die "no pude crear los objetos de Kueue (¿webhook de Kueue sin arrancar? kubectl -n kueue-system logs deploy/kueue-controller-manager)"

# --- 7. simulador DCGM ---------------------------------------------------------
info "7/8 Simulador de dcgm-exporter (gpu-sim/gpu-fault-simulator)"
"${K[@]}" apply -f gpu_fault_simulator/k8s/simulator.yaml
"${K[@]}" -n gpu-sim create configmap gpu-fault-simulator-code \
    --from-file=gpu_fault_simulator/exporter.py \
    --from-file=gpu_fault_simulator/faultstate.py \
    --from-file=gpu_fault_simulator/inventory.py \
    --dry-run=client -o yaml | "${K[@]}" apply -f -
"${K[@]}" -n gpu-sim rollout restart deploy/gpu-fault-simulator   # recoge cambios del código en relanzamientos
"${K[@]}" -n gpu-sim rollout status deploy/gpu-fault-simulator --timeout=300s

# --- 8. Prometheus + Grafana ---------------------------------------------------
if [[ "${SKIP_MONITORING}" -eq 1 ]]; then
    info "8/8 Prometheus/Grafana omitidos (--skip-monitoring)"
else
    info "8/8 Prometheus + Grafana (namespace monitoring)"
    "${K[@]}" apply -f monitoring/prometheus.yaml
    "${K[@]}" -n monitoring create configmap grafana-dashboards \
        --from-file=monitoring/grafana-dashboard-gpu.json --dry-run=client -o yaml | "${K[@]}" apply -f -
    "${K[@]}" apply -f monitoring/grafana.yaml
    "${K[@]}" -n monitoring rollout status deploy/prometheus --timeout=300s
    "${K[@]}" -n monitoring rollout status deploy/grafana --timeout=300s
fi

echo
info "Listo. Estado:"
"${K[@]}" get nodes -L nvidia.com/gpu.product,topology.nebius.ai/nvlink-domain
"${K[@]}" get clusterqueues,cohorts.kueue.x-k8s.io 2>/dev/null || "${K[@]}" get clusterqueues
cat <<EOF

Siguientes pasos (cada port-forward en su propia terminal):
  kubectl --context ${CTX} -n gpu-sim port-forward svc/gpu-fault-simulator 9400:9400
  kubectl --context ${CTX} -n monitoring port-forward svc/prometheus 9090:9090
  kubectl --context ${CTX} -n monitoring port-forward svc/grafana 3000:3000     # http://127.0.0.1:3000
Ejercicios: LAB_EXERCISES.md · Borrar todo: ./teardown_cluster.sh
EOF
