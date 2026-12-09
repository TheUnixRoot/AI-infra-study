#!/bin/bash
# Gemma 4 26B-A4B -> MoE podado + healing en DOS tandas H100 (familia `moe_gemma4`, families/moe_gemma4.json). Corre DENTRO del contenedor pytorch/pytorch@sha256:1262abc8... (cwd = bundle).
# NO se ha ejecutado en GPU de pago: la logica de ventanas/pasos esta probada en tests/test_moe_infra.py y los scripts de Python con un dummy.
#
#   PHASE=prune  (TANDA 0, ~45-80 min): descarga UNA vez el 26B (48 GiB, SHA-256 por shard), UN pase del profesor para (a) la cache top-64 de logits y (b) las estadisticas REAP de expertos, planes + `mask-eval`
#                (elige el criterio por variante con una medicion), poda de TODAS las variantes y sonda de micro_rows (ascendente, fail-fast) que mide los tok/s para dimensionar la Tanda 1.
#                Deja en la salida: K<K>/pruned (podado SIN ENTRENAR, BF16 safetensors: el "antes" de la comparativa), cache/ (cache top-64 del profesor), plans/, expert_stats.json, mask_eval.json,
#                sweep_*, plan_t1.json. NO entrena.
#   PHASE=heal   (TANDA 1): parte de lo que dejo la Tanda 0, copiado en el bucket a input/ (promote_moe.ps1): input/pruned/K<K>/ y input/cache/. NO descarga el 26B ni repasa el profesor.
#                Sonda rapida + un healing por variante con la ventana de tiempo repartida segun los tok/s medidos; exporta K<K>/merged (podado + LoRA fusionado, BF16) y K<K>/heal (log, evals, training_state).
# Las dos variantes comparten el MISMO profesor congelado; entre las dos tandas se hace offline el trabajo sin GPU (convertir, cuantizar, evaluar los podados sin entrenar contra E4B y Qwen4).
# bpb_eval.json (Tanda 0): PPL y bits por byte del PROFESOR 26B y de cada plan SIN ENTRENAR (router enmascarado) sobre WikiText-2 y la mezcla multilingue, con el esquema de llama-perplexity (validado contra el binario real).
# Variables (las fija train_command en el tfvars): PHASE, VARIANTS ("37 24"), EXTRA_PLANS ("64 48 40": solo se miden en mask-eval), CRITERIA ("reap count"), MICRO_SWEEP ("1 2 4"), ROWS_PER_STEP (16),
#   STEPS_MAX (400), MIN_STEPS (30), BUDGET_RESERVE (min de margen antes del tope duro, 14), EXPORT_MARGIN (min por variante para fusionar/subir, 6), STATS_ROWS (256), TOPK (64),
#   EXTRA_ARGS (argumentos extra de `heal train`), VERIFY_SHA (1).
set -uo pipefail
cd "$(dirname "$0")"
OUT="${OUT_DIR:-/opt/train/out}/klqat"
WORK=/opt/train/work
mkdir -p "$OUT" "$WORK"
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 HF_HOME=/opt/train/hf TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset HF_HUB_OFFLINE
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
IN=/opt/train/in
STAGE="$IN/model/moe26_stage"
DATA="$IN/data"
PHASE="${PHASE:-prune}"
VARIANTS="${VARIANTS:-37 24}"
EXTRA_PLANS="${EXTRA_PLANS:-64 48 40}"
CRITERIA="${CRITERIA:-reap count}"
MICRO_SWEEP="${MICRO_SWEEP:-1 2 4}"
ROWS_PER_STEP="${ROWS_PER_STEP:-16}"
STEPS_MAX="${STEPS_MAX:-400}"
MIN_STEPS="${MIN_STEPS:-30}"
BUDGET_RESERVE="${BUDGET_RESERVE:-14}"
EXPORT_MARGIN="${EXPORT_MARGIN:-6}"
STATS_ROWS="${STATS_ROWS:-256}"
TOPK="${TOPK:-64}"
VERIFY_SHA="${VERIFY_SHA:-1}"
SEQ=2048
NHELD=48

now_min() { echo $(( $(cut -d. -f1 /proc/uptime) / 60 )); }

moe_sweep_order() {
  # tamanos en orden numerico ASCENDENTE, sin duplicados; 2 si la lista esta vacia o algun token no es un entero positivo
  local IFS=$' \t\n' tok
  local -a toks=() norm=()
  read -r -d '' -a toks <<< "${1:-}" || true
  if [ "${#toks[@]}" -eq 0 ]; then echo "[run] FALLO: lista de micro_rows vacia" >&2; return 2; fi
  for tok in "${toks[@]}"; do
    case "$tok" in ''|*[!0-9]*) echo "[run] FALLO: micro_rows '$tok' no es un entero positivo" >&2; return 2;; esac
    if [ "$((10#$tok))" -le 0 ]; then echo "[run] FALLO: micro_rows '$tok' no es un entero positivo" >&2; return 2; fi
    norm+=("$((10#$tok))")
  done
  printf '%s\n' "${norm[@]}" | sort -n -u
}

moe_run_sweep() {
  # <lista> <callback>: sondas ascendentes, FAIL-FAST (tras el primer rc != 0 no prueba tamanos mayores). 0 todo OK, 1 una sonda fallo, 2 lista/callback invalidos.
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

moe_probe_rc_is_infra() { [ "${1:-}" = "2" ]; }     # rc 2 = entradas/imports/optimizador no disponible (NO es un dato de memoria); 1/3/4 (OOM, puerta, excepcion) SI lo son

moe_heal_steps() {
  # moe_heal_steps <ventana_min> <tok_s> <filas_por_paso> <steps_max> -> pasos que caben (85 % de los tok/s medidos en la sonda, que no incluye el paso del optimizador ni la evaluacion), tope steps_max
  awk -v w="$1" -v t="$2" -v r="$3" -v m="$4" -v seq="$SEQ" 'BEGIN { s = int(w * 60 * t * 0.85 / (r * seq)); if (s > m) s = m; if (s < 0) s = 0; print s }'
}

moe_variant_window() {
  # moe_variant_window <minutos_restantes> <variantes_pendientes> <margen_por_variante> -> minutos de CALCULO de la variante actual (reparto igual del tiempo que queda)
  awk -v rem="$1" -v n="$2" -v mg="$3" 'BEGIN { w = rem / n - mg; if (w < 0) w = 0; printf "%.1f\n", w }'
}

moe_phase_ok() { case "${1:-}" in prune|heal) return 0;; *) return 1;; esac; }

if [ "${MOE_SOURCE_ONLY:-0}" = "1" ]; then return 0 2>/dev/null || exit 0; fi

STAGES="$OUT/stages.jsonl"
stage_begin() { STAGE_NAME="$1"; STAGE_T0=$(date +%s); echo "[run] === $1 | uptime=$(cut -d. -f1 /proc/uptime)s | $(date -u +%FT%TZ)"; }
stage_end() { echo "{\"stage\":\"$STAGE_NAME\",\"rc\":$1,\"seconds\":$(( $(date +%s) - STAGE_T0 )),\"uptime_min\":$(now_min)}" >> "$STAGES"; }
finish() {   # finish <rc> <razon>: escribe summary.json y sale; el trap de cloud-init sube out/ y borra el servidor
  echo "{\"phase\":\"$PHASE\",\"rc\":$1,\"reason\":\"$2\",\"variants\":\"$VARIANTS\",\"uptime_min\":$(now_min)}" > "$OUT/summary.json"
  echo "[run] FIN rc=$1 ($2) | uptime=$(cut -d. -f1 /proc/uptime)s"
  ls -la "$OUT" | head -30
  exit "$1"
}
must() { local name="$1"; shift; stage_begin "$name"; "$@"; local rc=$?; stage_end "$rc"; [ "$rc" -eq 0 ] || finish "$rc" "fallo en la etapa $name"; }

echo "[run] inicio moe_gemma4 PHASE=$PHASE | uptime=$(cut -d. -f1 /proc/uptime)s | MAX_MINUTES=${MAX_MINUTES:-?} | $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python --version
moe_phase_ok "$PHASE" || finish 1 "PHASE=$PHASE no es prune|heal"
MAXM="${MAX_MINUTES:-240}"
BUDGET_MIN=$(( MAXM - BUDGET_RESERVE ))

# --- entradas
for f in moe_stage_report.json; do [ -f "$STAGE/$f" ] || { echo "[run] FALLO: falta $STAGE/$f (run.ps1 -Job klqat -Stage)"; finish 1 "falta moe_stage_report.json"; }; done
for f in rows.npy heldout_ids.npy data_manifest.json eval_wiki.txt mix_text.txt; do [ -f "$DATA/$f" ] || { echo "[run] FALLO: falta $DATA/$f"; finish 1 "falta $f"; }; done
python - <<'PY' || finish 1 "moe_stage_report.json no marca pass=true o el corpus no cuadra"
import json
import numpy as np
r = json.load(open("/opt/train/in/model/moe26_stage/moe_stage_report.json"))
assert r.get("pass") is True, r.get("errors")
rows = np.load("/opt/train/in/data/rows.npy", mmap_mode="r")
assert rows.shape[1] == 2048 and rows.shape[0] == r["corpus_rows"], (rows.shape, r["corpus_rows"])
print("stage_report OK:", r["repo"], r["hub_sha"][:10], "| filas", rows.shape)
PY
python - <<'PY' || finish 1 "el bundle no coincide con bundle_manifest.json"
import hashlib, json, pathlib
m = json.loads(pathlib.Path("bundle_manifest.json").read_text())
bad = [f for f, h in m["files"].items() if hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest() != h]
assert not bad, bad
print("bundle OK:", len(m["files"]), "ficheros")
PY
python - <<'PY' || finish 1 "torch distinto de 2.14.1+cu126 o sin CUDA"
import torch
assert torch.__version__ == "2.14.1+cu126", torch.__version__
assert torch.cuda.is_available()
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
PY

stage_begin setup
pip install -q -r requirements_moe_gemma4.txt || { echo "[run] pip fallo, reintento"; sleep 5; pip install -q -r requirements_moe_gemma4.txt; } || { stage_end 1; finish 1 "pip"; }
python -m pip freeze | grep -iE "^(torch|transformers|safetensors|numpy|gguf|tokenizers|huggingface|bitsandbytes|triton)" > "$OUT/env_freeze_$PHASE.txt"
cat "$OUT/env_freeze_$PHASE.txt"
python - <<'PY' || { stage_end 1; finish 1 "el resolver de pip cambio torch o bitsandbytes/transformers no funcionan"; }
import torch, transformers
assert torch.__version__ == "2.14.1+cu126", torch.__version__
assert transformers.__version__ == "5.26.0", transformers.__version__
from transformers.models.gemma4 import modeling_gemma4  # noqa: F401
import bitsandbytes as bnb
p = torch.nn.Parameter(torch.randn(8192, device="cuda"))
o = bnb.optim.AdamW8bit([p], lr=1e-3)
p.grad = torch.randn_like(p)
o.step()
print("transformers", transformers.__version__, "| AdamW8bit en CUDA OK")
PY
stage_end 0

if [ "$PHASE" = "prune" ]; then
  CACHE="$OUT/cache"            # la cache del profesor se CONSERVA en la salida: la Tanda 1 la reutiliza
  pruned_dir() { echo "$OUT/K$1/pruned"; }

  # --- descarga del 26B (publico, sin token) y verificacion de bytes
  stage_begin download
  python - <<'PY'
import hashlib, json, os, sys
from pathlib import Path
from huggingface_hub import snapshot_download
r = json.load(open("/opt/train/in/model/moe26_stage/moe_stage_report.json"))
dst = Path("/opt/train/work/orig")
snapshot_download(r["repo"], revision=r["hub_sha"], local_dir=str(dst), max_workers=8)
bad = []
for s in r["shards"]:
    p = dst / s["name"]
    if not p.exists() or p.stat().st_size != s["size"]:
        bad.append((s["name"], "tamano"))
        continue
    if os.environ.get("VERIFY_SHA", "1") == "1":
        h = hashlib.sha256()
        with p.open("rb") as f:
            for ch in iter(lambda: f.read(64 << 20), b""):
                h.update(ch)
        if h.hexdigest() != s["sha256"]:
            bad.append((s["name"], "sha256"))
print("descarga verificada" if not bad else f"DESCARGA INCORRECTA: {bad}")
sys.exit(1 if bad else 0)
PY
  rc=$?; stage_end $rc; [ "$rc" -eq 0 ] || finish "$rc" "descarga del 26B incorrecta"
  df -h /opt/train | tail -1

  # --- profesor: UN pase para cache top-k + estadisticas de expertos
  must teacher python heal_gemma4_moe.py cache --model-dir "$WORK/orig" --tokens "$DATA/rows.npy" --out "$CACHE" --topk "$TOPK" --micro-rows 4 --device cuda \
    --stats-rows "$STATS_ROWS" --stats-out "$OUT/expert_stats.json"
  python - <<'PY' || finish 1 "estadisticas o cache del profesor invalidas"
import json, math
import numpy as np
s = json.load(open("/opt/train/out/klqat/expert_stats.json"))
assert s["num_experts"] == 128 and s["top_k"] == 8 and len(s["layers"]) == 30, (s["num_experts"], s["top_k"], len(s["layers"]))
for li, l in s["layers"].items():
    assert sum(l["count"]) == l["tokens"] * 8, (li, sum(l["count"]), l["tokens"])
    assert all(math.isfinite(x) for x in l["reap"]), li
m = json.load(open("/opt/train/out/klqat/cache/meta.json"))
rows = np.load("/opt/train/in/data/rows.npy", mmap_mode="r")
assert m["rows"] == rows.shape[0] and m["topk"] == 64, m
print("estadisticas OK:", s["tokens_processed"], "tokens | cache OK:", m["rows"], "filas")
PY

  # --- planes + mask-eval (decide el criterio por variante con una medicion, no a ojo)
  stage_begin plans
  mkdir -p "$OUT/plans"
  PLAN_FILES=()
  for K in $VARIANTS $EXTRA_PLANS; do
    for C in $CRITERIA; do
      [ -f "$OUT/plans/${C}_${K}.json" ] || python calibrate_and_prune_gemma4_moe.py plan --stats "$OUT/expert_stats.json" --target-experts "$K" --criterion "$C" --out "$OUT/plans/${C}_${K}.json" > /dev/null || { stage_end 1; finish 1 "plan ${C}_${K}"; }
      PLAN_FILES+=("$OUT/plans/${C}_${K}.json")
    done
  done
  stage_end 0
  must mask_eval python calibrate_and_prune_gemma4_moe.py mask-eval --model-dir "$WORK/orig" --tokens "$DATA/rows.npy" --cache "$CACHE" --plans "${PLAN_FILES[@]}" --tail "$NHELD" \
    --micro-rows 2 --device cuda --out "$OUT/mask_eval.json" \
    --bpb-text "wiki=$DATA/eval_wiki.txt:32" "mix=$DATA/mix_text.txt:20" --tokenizer "$WORK/orig/tokenizer.json" --bpb-ctx 512 --bpb-out "$OUT/bpb_eval.json"
  python - <<'PY' || finish 1 "mask_eval.json invalido"
import json, math
d = json.load(open("/opt/train/out/klqat/mask_eval.json"))
assert all(math.isfinite(v) for v in d.values()), d
print({k: round(v, 3) for k, v in d.items()})
PY

  # --- criterio por variante: el de menor KL en mask-eval
  declare -A CHOSEN
  for K in $VARIANTS; do
    CHOSEN[$K]="$(python - "$K" $CRITERIA <<'PY'
import json, sys
d = json.load(open("/opt/train/out/klqat/mask_eval.json"))
k, crits = sys.argv[1], sys.argv[2:]
print(min(crits, key=lambda c: d[f"{c}_{k}"]))
PY
)"
    echo "[run] variante K=$K: criterio elegido por mask-eval = ${CHOSEN[$K]}"
  done

  # --- poda de todas las variantes (el podado SIN ENTRENAR se conserva en la salida) y liberacion del original
  for K in $VARIANTS; do
    mkdir -p "$OUT/K$K"
    must "prune_$K" python calibrate_and_prune_gemma4_moe.py prune --model-dir "$WORK/orig" --plan "$OUT/plans/${CHOSEN[$K]}_${K}.json" --out "$(pruned_dir "$K")" --text-only
    cp "$(pruned_dir "$K")/pruning_report.json" "$OUT/K$K/"
    echo "{\"variant\":$K,\"criterion\":\"${CHOSEN[$K]}\"}" >> "$OUT/variants_chosen.jsonl"
  done
  rm -rf "$WORK/orig"
  df -h /opt/train | tail -1
else
  CACHE="$IN/cache"
  pruned_dir() { echo "$IN/pruned/K$1"; }
  stage_begin inputs_t1
  for K in $VARIANTS; do
    [ -f "$(pruned_dir "$K")/config.json" ] && ls "$(pruned_dir "$K")"/*.safetensors > /dev/null 2>&1 || { stage_end 1; finish 1 "falta el podado de K=$K en $(pruned_dir "$K") (promote_moe.ps1)"; }
  done
  [ -f "$CACHE/meta.json" ] && [ -f "$CACHE/topk_idx.npy" ] || { stage_end 1; finish 1 "falta la cache del profesor en $CACHE (promote_moe.ps1)"; }
  stage_end 0
fi

# --- sonda de micro_rows sobre la variante MAS GRANDE (peor caso de memoria)
KMAX="$(printf '%s\n' $VARIANTS | sort -rn | head -1)"
probe_cb() {
  python heal_gemma4_moe.py train --model-dir "$(pruned_dir "$KMAX")" --teacher-cache "$CACHE" --tokens "$DATA/rows.npy" --out "$OUT/sweep_${PHASE}_mr$1" --device cuda --optimizer adamw8bit \
    --steps 3 --rows-per-step "$1" --micro-rows "$1" --eval-rows "$NHELD" --probe ${EXTRA_ARGS:-}
}
stage_begin probe
moe_run_sweep "$MICRO_SWEEP" probe_cb; rc=$?
echo "{\"results\":\"${MOE_SWEEP_RESULTS:-}\",\"failed\":\"${MOE_SWEEP_FAILED:-}\",\"skipped\":\"${MOE_SWEEP_SKIPPED:-}\"}" > "$OUT/sweep_summary_$PHASE.json"
for r in ${MOE_SWEEP_RESULTS:-}; do
  if moe_probe_rc_is_infra "${r#*:}"; then stage_end 2; finish 2 "fallo de infraestructura (rc 2) en la sonda micro_rows=${r%%:*}"; fi
done
BEST_MR=""
for r in ${MOE_SWEEP_RESULTS:-}; do [ "${r#*:}" = "0" ] && BEST_MR="${r%%:*}"; done
stage_end "$rc"
[ -n "$BEST_MR" ] || finish 3 "ninguna sonda de micro_rows paso (ver sweep_summary_$PHASE.json)"
TOKS="$(python -c "import json; print(json.load(open('$OUT/sweep_${PHASE}_mr$BEST_MR/gate_minute2.json'))['tok_s'])")"
PEAK="$(python -c "import json; print(json.load(open('$OUT/sweep_${PHASE}_mr$BEST_MR/gate_minute2.json')).get('peak_allocated_gib'))")"
echo "[run] sonda: micro_rows=$BEST_MR tok/s medidos=$TOKS pico VRAM=$PEAK GiB"
echo "{\"micro_rows\":$BEST_MR,\"tok_s\":$TOKS,\"peak_vram_gib\":$PEAK,\"probed_on_K\":$KMAX,\"rows_per_step\":$ROWS_PER_STEP}" > "$OUT/plan_t1.json"
while [ $(( ROWS_PER_STEP % BEST_MR )) -ne 0 ]; do BEST_MR=$(( BEST_MR - 1 )); done

if [ "$PHASE" = "prune" ]; then
  finish 0 "tanda 0 completada: podados sin entrenar en K<K>/pruned, cache del profesor en cache/, tok/s medidos $TOKS (plan_t1.json)"
fi

# --- healing, variante a variante: la ventana de cada una sale del tiempo que queda y de los tok/s medidos
NV=$(echo $VARIANTS | wc -w)
DONE=0
for K in $VARIANTS; do
  LEFT=$(( NV - DONE ))
  REM=$(( BUDGET_MIN - $(now_min) ))
  WIN="$(moe_variant_window "$REM" "$LEFT" "$EXPORT_MARGIN")"
  STEPS="$(moe_heal_steps "$WIN" "$TOKS" "$ROWS_PER_STEP" "$STEPS_MAX")"
  echo "[run] variante K=$K: quedan ${REM} min, ventana de calculo ${WIN} min, pasos=${STEPS} (min ${MIN_STEPS})"
  if [ "$STEPS" -lt "$MIN_STEPS" ]; then
    echo "[run] AVISO: la variante K=$K no cabe (pasos $STEPS < $MIN_STEPS): se omite"
    echo "{\"variant\":$K,\"skipped\":true,\"steps\":$STEPS,\"window_min\":$WIN}" >> "$OUT/variants.jsonl"
    DONE=$(( DONE + 1 )); continue
  fi
  stage_begin "heal_$K"
  mkdir -p "$OUT/K$K"
  python heal_gemma4_moe.py train --model-dir "$(pruned_dir "$K")" --teacher-cache "$CACHE" --tokens "$DATA/rows.npy" --out "$OUT/K$K/heal" --device cuda --optimizer adamw8bit \
    --steps "$STEPS" --rows-per-step "$ROWS_PER_STEP" --micro-rows "$BEST_MR" --eval-rows "$NHELD" --eval-every 25 --ckpt-every 50 --max-minutes "$WIN" --diverge-factor 3 \
    --export-merged "$OUT/K$K/merged" ${EXTRA_ARGS:-}
  rc=$?; stage_end "$rc"
  echo "{\"variant\":$K,\"rc\":$rc,\"steps_planned\":$STEPS,\"window_min\":$WIN,\"micro_rows\":$BEST_MR}" >> "$OUT/variants.jsonl"
  DONE=$(( DONE + 1 ))
done

NEXP=$(ls -d "$OUT"/K*/merged 2>/dev/null | wc -l | tr -d ' ')
[ "$NEXP" -ge 1 ] || finish 4 "ninguna variante exporto un modelo fusionado"
finish 0 "tanda 1 completada: $NEXP variante(s) exportada(s)"
