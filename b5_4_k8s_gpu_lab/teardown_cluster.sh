#!/usr/bin/env bash
# ==============================================================================
# teardown_cluster.sh - Borra el clúster kind del laboratorio B5.4. Idempotente (si no existe, no hace nada).
#
# Uso: ./teardown_cluster.sh [-h]
# Solo elimina el clúster (los contenedores-nodo de kind y su contexto de kubeconfig). NO borra imágenes de Docker
# ni ejecuta "docker system prune": si quieres recuperar espacio, revisa tú qué imágenes son del lab
# (kindest/node, y las que se descargaron dentro del nodo desaparecen con él).
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

for arg in "$@"; do
    case "${arg}" in
        -h|--help) sed -n '3,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "[ERROR] Argumento no reconocido: ${arg}" >&2; exit 2 ;;
    esac
done

CLUSTER_NAME="$(grep -E '^CLUSTER_NAME=' versions.env | cut -d= -f2)"
[[ -n "${CLUSTER_NAME}" ]] || { echo "[ERROR] CLUSTER_NAME vacío en versions.env" >&2; exit 1; }

command -v kind >/dev/null 2>&1 || { echo "[ERROR] 'kind' no está en el PATH." >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "[ERROR] Docker no responde: arráncalo para poder borrar el clúster." >&2; exit 1; }

if kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
    echo "[teardown] borrando el clúster kind '${CLUSTER_NAME}' ..."
    kind delete cluster --name "${CLUSTER_NAME}"
    echo "[teardown] hecho."
else
    echo "[teardown] el clúster '${CLUSTER_NAME}' no existe: nada que hacer."
fi
