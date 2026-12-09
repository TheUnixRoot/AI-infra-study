#!/usr/bin/env bash
# Runner de la poda + healing de Gemma 4 26B-A4B (borrador de la Tanda 0 en 1x H100). NO se ha ejecutado en GPU de pago: lo que se ha probado es el barrido (moe_run_sweep, con un
# callback falso en verify_offline.py), la sintaxis (`bash -n`) y los scripts de Python con el modelo dummy.
#
#   ./run_gemma4_moe.sh --smoke-test          # 0 EUR, ~30 s: verify_offline.py --skip-gguf en local
#   PHASE=teacher   ./run_gemma4_moe.sh       # (H100) calibracion de expertos + cache top-k del profesor, ambas con el 26B SIN podar
#   PHASE=prune     ./run_gemma4_moe.sh       # (H100) plan REAP + poda a TARGET_EXPERTS (BF16, solo texto) y libera el original
#   PHASE=probe     ./run_gemma4_moe.sh       # (H100) barrido ASCENDENTE de MICRO_SWEEP (defecto "1 2 4"), se detiene en el primer fallo; mide tok/s y pico de VRAM
#   PHASE=heal      ./run_gemma4_moe.sh       # (H100) healing con el micro_rows elegido; deja training_state/ y, con EXPORT=1, el checkpoint fusionado
#   PHASE=export    ./run_gemma4_moe.sh       # (H100) convert_hf_to_gguf.py oficial -> BF16 -> llama-quantize Q4_K_M
#
# Variables: MODEL_DIR (26B original), PRUNED_DIR, TOKENS (filas .npy), CACHE_DIR, TARGET_EXPERTS (64|48|32), OUT_DIR, OPTIMIZER (adamw8bit), STEPS, MICRO_ROWS, LLAMA_SRC (arbol oficial).
# Nunca imprime credenciales. Telemetria: nvidia-smi dmon (gpu_dmon.txt) + pico de VRAM de PyTorch en gate_minute2.json y train_log.jsonl.

moe_sweep_order() {
  # moe_sweep_order "<lista>": tamanos en orden numerico ASCENDENTE, sin duplicados, uno por linea. Devuelve 2 si la lista esta vacia o algun token no es un entero positivo.
  local IFS=$' \t\n' tok
  local -a toks=() norm=()
  read -r -d '' -a toks <<< "${1:-}" || true
  if [ "${#toks[@]}" -eq 0 ]; then echo "[run] FALLO: lista de micro_rows vacia" >&2; return 2; fi
  for tok in "${toks[@]}"; do
    case "$tok" in
      ''|*[!0-9]*) echo "[run] FALLO: micro_rows '$tok' no es un entero positivo" >&2; return 2;;
    esac
    if [ "$((10#$tok))" -le 0 ]; then echo "[run] FALLO: micro_rows '$tok' no es un entero positivo" >&2; return 2; fi
    norm+=("$((10#$tok))")
  done
  printf '%s\n' "${norm[@]}" | sort -n -u
}

moe_run_sweep() {
  # moe_run_sweep "<lista>" <callback>: llama `<callback> <micro_rows>` en orden ascendente y SE DETIENE tras el primer rc != 0 (fail-fast: no prueba un tamano mayor despues de que uno
  # menor falle). Devuelve 0 si todo paso, 1 si una sonda fallo, 2 si la lista o el callback no son validos. Deja MOE_SWEEP_RESULTS ("mr:rc ..."), MOE_SWEEP_FAILED y MOE_SWEEP_SKIPPED.
  local list="${1:-}" cb="${2:-}" order mr rc
  MOE_SWEEP_RESULTS=""; MOE_SWEEP_FAILED=""; MOE_SWEEP_SKIPPED=""
  if [ -z "$cb" ]; then echo "[run] FALLO: moe_run_sweep necesita un callback" >&2; return 2; fi
  order="$(moe_sweep_order "$list")" || return 2
  for mr in $order; do
    if [ -n "$MOE_SWEEP_FAILED" ]; then MOE_SWEEP_SKIPPED="${MOE_SWEEP_SKIPPED:+$MOE_SWEEP_SKIPPED }$mr"; continue; fi
    echo "[run] sweep: micro_rows=$mr"
    "$cb" "$mr"; rc=$?
    MOE_SWEEP_RESULTS="${MOE_SWEEP_RESULTS:+$MOE_SWEEP_RESULTS }$mr:$rc"
    if [ "$rc" -ne 0 ]; then MOE_SWEEP_FAILED="$mr"; fi
  done
  if [ -n "$MOE_SWEEP_FAILED" ]; then
    echo "[run] sweep: FALLO en micro_rows=$MOE_SWEEP_FAILED | resultados (mr:rc)=$MOE_SWEEP_RESULTS | omitidos=${MOE_SWEEP_SKIPPED:-ninguno}"
    return 1
  fi
  echo "[run] sweep: OK | resultados (mr:rc)=$MOE_SWEEP_RESULTS"
  return 0
}

moe_probe_rc_is_infra() {
  # rc 2 = entradas/imports/optimizador no disponible (NO es un dato de memoria). rc 1/3/4 (OOM, puerta, excepcion) son datos del barrido.
  [ "${1:-}" = "2" ]
}

if [ "${MOE_SOURCE_ONLY:-0}" = "1" ]; then return 0 2>/dev/null || exit 0; fi

set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python}"
if [ "${1:-}" = "--smoke-test" ]; then
  exec "$PY" "$HERE/verify_offline.py" --skip-gguf --report "${REPORT:-$HERE/verify_offline_report.json}"
fi

PHASE="${PHASE:-}"
OUT="${OUT_DIR:-/opt/train/out}/moe"
MODEL_DIR="${MODEL_DIR:-/opt/train/in/gemma-4-26B-A4B-it}"
PRUNED_DIR="${PRUNED_DIR:-/opt/train/work/pruned}"
TOKENS="${TOKENS:-/opt/train/in/data/rows.npy}"
CACHE_DIR="${CACHE_DIR:-/opt/train/work/teacher_cache}"
TARGET_EXPERTS="${TARGET_EXPERTS:-64}"
OPTIMIZER="${OPTIMIZER:-adamw8bit}"
STEPS="${STEPS:-300}"
MICRO_ROWS="${MICRO_ROWS:-1}"
MICRO_SWEEP="${MICRO_SWEEP:-1 2 4}"
LLAMA_SRC="${LLAMA_SRC:-/opt/train/llama.cpp}"
case "$OPTIMIZER" in adamw_torch_fused|adamw8bit) ;; *) echo "[run] FALLO: OPTIMIZER=$OPTIMIZER no es adamw_torch_fused|adamw8bit"; exit 1;; esac
mkdir -p "$OUT" "$PRUNED_DIR"
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$HERE" || exit 1
echo "[run] PHASE=$PHASE optimizer=$OPTIMIZER target_experts=$TARGET_EXPERTS | uptime=$(cut -d. -f1 /proc/uptime)s | $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi dmon -s mu -d 5 > "$OUT/gpu_dmon_${PHASE}.txt" 2>&1 &
DMON_PID=$!
trap 'kill "$DMON_PID" 2>/dev/null' EXIT

probe_cb() {   # una sonda de MICRO_ROWS=$1: pocos pasos, sin evaluacion ni guardados (--probe); el rc del entrenador es el dato
  "$PY" heal_gemma4_moe.py train --model-dir "$PRUNED_DIR" --teacher-cache "$CACHE_DIR" --tokens "$TOKENS" --out "$OUT/sweep_mr$1" --device cuda --optimizer "$OPTIMIZER" \
    --steps 3 --rows-per-step "$1" --micro-rows "$1" --probe
}

case "$PHASE" in
  teacher)
    "$PY" heal_gemma4_moe.py cache --model-dir "$MODEL_DIR" --tokens "$TOKENS" --out "$CACHE_DIR" --topk 64 --device cuda || exit $?
    "$PY" calibrate_and_prune_gemma4_moe.py calibrate --model-dir "$MODEL_DIR" --tokens "$TOKENS" --out "$OUT/expert_stats.json" --device cuda || exit $?
    ;;
  prune)
    "$PY" calibrate_and_prune_gemma4_moe.py plan --stats "$OUT/expert_stats.json" --target-experts "$TARGET_EXPERTS" --criterion reap --out "$OUT/pruning_plan.json" || exit $?
    "$PY" calibrate_and_prune_gemma4_moe.py prune --model-dir "$MODEL_DIR" --plan "$OUT/pruning_plan.json" --out "$PRUNED_DIR" --text-only || exit $?
    cp "$PRUNED_DIR/pruning_report.json" "$OUT/" ; cat "$OUT/pruning_report.json"
    ;;
  probe)
    moe_run_sweep "$MICRO_SWEEP" probe_cb; rc=$?
    echo "{\"results\": \"${MOE_SWEEP_RESULTS:-}\", \"failed\": \"${MOE_SWEEP_FAILED:-}\", \"skipped\": \"${MOE_SWEEP_SKIPPED:-}\"}" > "$OUT/sweep_summary.json"
    for r in ${MOE_SWEEP_RESULTS:-}; do
      if moe_probe_rc_is_infra "${r#*:}"; then echo "[run] FALLO de infraestructura (rc 2) en micro_rows=${r%%:*}: no es un dato de memoria"; exit 2; fi
    done
    exit $rc
    ;;
  heal)
    EXTRA=()
    [ "${EXPORT:-0}" = "1" ] && EXTRA+=(--export-merged "$OUT/merged")
    "$PY" heal_gemma4_moe.py train --model-dir "$PRUNED_DIR" --teacher-cache "$CACHE_DIR" --tokens "$TOKENS" --out "$OUT/heal" --device cuda --optimizer "$OPTIMIZER" \
      --steps "$STEPS" --rows-per-step "$((MICRO_ROWS * 8))" --micro-rows "$MICRO_ROWS" ${EXTRA[@]+"${EXTRA[@]}"}
    exit $?
    ;;
  export)
    [ -f "$LLAMA_SRC/convert_hf_to_gguf.py" ] || { echo "[run] FALLO: falta $LLAMA_SRC/convert_hf_to_gguf.py (arbol oficial de llama.cpp, mismo commit que los binarios)"; exit 1; }
    "$PY" "$LLAMA_SRC/convert_hf_to_gguf.py" "$OUT/merged" --outfile "$OUT/gemma4-26b-a4b-pruned-BF16.gguf" --outtype bf16 || exit $?
    "${LLAMA_QUANTIZE:-llama-quantize}" "$OUT/gemma4-26b-a4b-pruned-BF16.gguf" "$OUT/gemma4-26b-a4b-pruned-Q4_K_M.gguf" Q4_K_M || exit $?
    ;;
  *)
    echo "[run] FALLO: PHASE='$PHASE' no es teacher|prune|probe|heal|export (o usa --smoke-test)"; exit 1;;
esac
