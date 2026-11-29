#!/usr/bin/env bash
# B4.4 [CLD] · nccl-tests en una VM con >= 2 GPUs (~1 h). Lee README.md antes de alquilar nada.
#
#   bash run_nccl_lab.sh --dry-run     # [PREP] sin GPU: muestra el plan y prueba el parser (0 €)
#   bash run_nccl_lab.sh               # [CLD] en la VM: topología, build, matriz P2P on/off, parseo
#
# Variables: NCCL_TESTS_TAG (v2.22.0) · MAXB (tamaño máximo, 1G) · TESTS ("all_reduce_perf all_gather_perf alltoall_perf")
#            CUDA_HOME (/usr/local/cuda) · NCCL_HOME (/usr) · NGPU (todas) · OUT (./artifacts) · WORK (./work)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NCCL_TESTS_TAG="${NCCL_TESTS_TAG:-v2.22.0}"
MAXB="${MAXB:-1G}"
TESTS="${TESTS:-all_reduce_perf all_gather_perf alltoall_perf}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
NCCL_HOME="${NCCL_HOME:-/usr}"
OUT="${OUT:-$HERE/artifacts}"
WORK="${WORK:-$HERE/work}"
DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1

die() { echo "❌ $*" >&2; exit 1; }
py() { local p; for p in "${PYTHON:-}" python3 python; do [[ -n "$p" ]] && "$p" -c "import sys" >/dev/null 2>&1 && { "$p" "$@"; return; }; done; die "falta Python 3 (o exporta PYTHON=...)"; }

if [[ $DRY == 1 ]]; then
  echo "== [PREP] plan (no se ejecuta nada en GPU) =="
  echo "1. sudo shutdown -h +90    # auto-apagado de seguridad (AGENTS.md)"
  echo "2. nvidia-smi topo -m > $OUT/topo.txt ; nvidia-smi nvlink --status"
  echo "3. git clone --depth 1 --branch $NCCL_TESTS_TAG https://github.com/NVIDIA/nccl-tests && make -j CUDA_HOME=$CUDA_HOME NCCL_HOME=$NCCL_HOME"
  for t in $TESTS; do for p2p in 1 0; do
    echo "4. NCCL_P2P_DISABLE=$((1 - p2p)) NCCL_DEBUG=INFO ./build/$t -b 8 -e $MAXB -f 2 -g \$NGPU > raw/${t}_p2p${p2p}.log"
  done; done
  echo "5. python3 parse_nccl_results.py $OUT/raw/*.log --out $OUT"
  echo; echo "== prueba del parser =="
  (cd "$HERE" && py -m unittest discover -s tests)
  exit 0
fi

# ------------------------------------------------------------------ [CLD] preflight
command -v nvidia-smi >/dev/null || die "no hay nvidia-smi: ¿estás en la VM con GPU?"
NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
[[ "$NGPU" -ge 2 ]] || die "hacen falta >= 2 GPUs (hay $NGPU)"
[[ -x "$CUDA_HOME/bin/nvcc" ]] || die "no encuentro nvcc en $CUDA_HOME/bin (exporta CUDA_HOME)"
[[ -f "$NCCL_HOME/include/nccl.h" ]] || die "no encuentro nccl.h en $NCCL_HOME/include: instala libnccl2 y libnccl-dev (guía de instalación de NCCL) o exporta NCCL_HOME"
if ! { command -v shutdown >/dev/null && [[ -e /run/systemd/shutdown/scheduled ]]; }; then
  echo "⚠️  No veo un apagado programado. Recomendado ANTES de seguir: sudo shutdown -h +90"
fi

mkdir -p "$OUT/raw" "$WORK"
nvidia-smi topo -m | tee "$OUT/topo.txt"
nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,memory.total --format=csv > "$OUT/gpus.csv"
nvidia-smi nvlink --status > "$OUT/nvlink.txt" 2>&1 || echo "(sin NVLink o comando no soportado)" > "$OUT/nvlink.txt"

# ------------------------------------------------------------------ build
if [[ ! -x "$WORK/nccl-tests/build/all_reduce_perf" ]]; then
  rm -rf "$WORK/nccl-tests"
  git clone --depth 1 --branch "$NCCL_TESTS_TAG" https://github.com/NVIDIA/nccl-tests "$WORK/nccl-tests"
  make -C "$WORK/nccl-tests" -j "$(nproc)" CUDA_HOME="$CUDA_HOME" NCCL_HOME="$NCCL_HOME"
fi

# ------------------------------------------------------------------ matriz P2P on/off
for t in $TESTS; do
  for p2p in 1 0; do
    log="$OUT/raw/${t}_p2p${p2p}.log"
    echo "== $t · P2P $([[ $p2p == 1 ]] && echo on || echo off) → $log"
    NCCL_P2P_DISABLE=$((1 - p2p)) NCCL_DEBUG=INFO \
      "$WORK/nccl-tests/build/$t" -b 8 -e "$MAXB" -f 2 -g "$NGPU" > "$log" 2>&1 || echo "⚠️  $t terminó con error (ver $log)"
  done
done

grep -h " via " "$OUT"/raw/*_p2p*.log | sed -E 's/^[^]]*\] //' | sort | uniq -c | sort -rn | head -40 > "$OUT/transports.txt" || true
py "$HERE/parse_nccl_results.py" "$OUT"/raw/*.log --out "$OUT"
cat "$OUT/nccl_report.md"
echo
echo "✅ Hecho. Descarga $OUT/ (scp -r) y DESTRUYE la instancia (no basta con apagarla si el disco se factura)."
