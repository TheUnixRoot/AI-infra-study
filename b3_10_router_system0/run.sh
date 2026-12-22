#!/usr/bin/env bash
# B3.10 router System 0: CPU only. Needs numpy, scikit-learn >= 1.6, Node 22 and a gateway checkout with out/bench/lh-*.json
# (see SPEC.md and, in the gateway repo, docs/ROUTING_LINEAR_HEADS.md).
#   GATEWAY=/ruta ./run.sh [--smoke-test]
set -euo pipefail
cd "$(dirname "$0")"
: "${GATEWAY:?define GATEWAY=/ruta/al/repo/del/gateway}"
[ -f "$GATEWAY/out/bench/lh-records.json" ] || { echo "faltan datos: $GATEWAY/out/bench/lh-*.json" >&2; exit 1; }
models="$(mktemp -d)"
trap 'rm -rf "$models"' EXIT
"${PYTHON_BIN:-python3}" system0.py --gateway "$GATEWAY" --models-dir "$models" "$@"
node latency.mjs "$models" "$@"
