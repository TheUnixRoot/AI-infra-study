#!/bin/bash
# KL-QAT N3A-1 (Qwen3.5-2B o 4B, SIZE=2b|4b): corre DENTRO del contenedor pytorch/pytorch@sha256:1262abc8... (cwd = bundle) en la VM H100 de Scaleway.
# El tope duro y el borrado del servidor los hace cloud-init (watchdog a MAX_MINUTES + trap de salida); este script no debe colgarse.
# Entradas subidas por `run.ps1 -Job klqat -Stage`: /opt/train/in/model/qwen35_${SIZE}_n3a1_stage/{T.gguf,S_rot.gguf,tokenizer.json,parity_report.json} y /opt/train/in/data.
#   PHASE=gate  -> Tanda 0: gate0 (con paridad fla-vs-torch en GPU) + sonda de entrenamiento de PROBE_STEPS pasos (mide tok/s y VRAM reales; no entrena de verdad).
#   PHASE=train -> Tanda 1: UNA sola corrida (sin --resume-from) de STEPS pasos con el cosine completo; resume.pt periodico cada CKPT_EVERY pasos.
# Variables (las fija train_command en el tfvars): SIZE (2b por defecto; 4b usa --embd-mode scales salvo EMBD_MODE), PHASE, STEPS, ROWS, MICRO_ROWS, PROBE_STEPS, TRAIN_MAX_EUR, EXTRA_ARGS.
#   MICRO_SWEEP="4 8 16" (solo PHASE=gate): tras el gate0, una sonda de PROBE_STEPS pasos por cada micro_rows (cada una en $OUT/sweep_mr<N>/; se borran packs y resume.pt de cada sonda; cada sonda usa --probe: sin eval de paso 0 ni estado).
#       El barrido corre en orden ASCENDENTE y SE DETIENE en el primer fallo (si micro_rows N da OOM, nunca se prueba un tamano mayor). Un fallo de sonda es un DATO:
#       la tanda termina con rc 0 y el resultado queda en $OUT/sweep_summary.json ({micro_rows, rc} por sonda + tamanos omitidos).
#       Con adamw8bit (4B) la sonda recomendada es MICRO_SWEEP='2 4 8'. Alternativa documentada: MICRO_SWEEP='1 2' SOLO si micro_rows 2 falla el gate del minuto 2.
#   OPTIMIZER=adamw_torch_fused|adamw8bit (defecto: adamw8bit en 4b, adamw_torch_fused en 2b). adamw8bit = bitsandbytes AdamW8bit (estado ~2 B/param en vez de 8 B/param);
#       la Tanda 0 del 4B murio por OOM en el paso 2 al materializarse el estado fp32 de AdamW. El gate del minuto 2 ahora mantiene ese estado residente (paso 1 -> step lr=0 -> paso 2).
#   KEEP_STATE=lite|full|none (defecto FULL, decision del usuario 2026-12-07): estado de entrenamiento que se CONSERVA en el bucket (out/<tanda>/klqat/state_<modo>_step<N>.ptstate, sin descargarlo a casa).
#       lite = latentes fp32 + escalas, sin Adam (~9 GiB en 2B); full = con Adam (~27 GiB en 2B, continuacion exacta); none = no guardar.
#       (KEEP_LATENT=1 se sigue aceptando = lite; KEEP_LATENT=0 = none.) Promover para continuar: run.ps1 -PromoteState; luego USE_RESUME=1.
#   USE_RESUME=1: si existe /opt/train/in/resume/resume.pt (input/resume/ del bucket) el entrenador continua con --resume-from.

# ---- helpers del barrido de micro_rows. Van ANTES de cualquier efecto lateral: los tests hacen `KLQAT_SOURCE_ONLY=1 source run_klqat.sh` y los llaman.
klqat_sweep_order() {
  # klqat_sweep_order "<lista separada por espacios>": imprime los tamanos en orden numerico ASCENDENTE, sin duplicados, uno por linea.
  # Devuelve 2 si la lista esta vacia o si algun token no es un entero positivo.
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

klqat_run_sweep() {
  # klqat_run_sweep "<lista>" <callback>: llama `<callback> <micro_rows>` en orden ascendente y SE DETIENE tras el primer rc != 0 (nunca prueba un tamano mayor
  # despues de que uno menor haya fallado). Devuelve 0 si todas pasaron, 1 si alguna sonda fallo, 2 si la lista o el callback no son validos.
  # Deja KLQAT_SWEEP_RESULTS ("mr:rc mr:rc ..."), KLQAT_SWEEP_FAILED (tamano que fallo o vacio) y KLQAT_SWEEP_SKIPPED (tamanos no ejecutados).
  local list="${1:-}" cb="${2:-}" order mr rc
  KLQAT_SWEEP_RESULTS=""; KLQAT_SWEEP_FAILED=""; KLQAT_SWEEP_SKIPPED=""
  if [ -z "$cb" ]; then echo "[run] FALLO: klqat_run_sweep necesita un callback" >&2; return 2; fi
  order="$(klqat_sweep_order "$list")" || return 2
  for mr in $order; do
    if [ -n "$KLQAT_SWEEP_FAILED" ]; then KLQAT_SWEEP_SKIPPED="${KLQAT_SWEEP_SKIPPED:+$KLQAT_SWEEP_SKIPPED }$mr"; continue; fi
    echo "[run] sweep: micro_rows=$mr"
    "$cb" "$mr"; rc=$?
    KLQAT_SWEEP_RESULTS="${KLQAT_SWEEP_RESULTS:+$KLQAT_SWEEP_RESULTS }$mr:$rc"
    if [ "$rc" -ne 0 ]; then KLQAT_SWEEP_FAILED="$mr"; fi
  done
  if [ -n "$KLQAT_SWEEP_FAILED" ]; then
    echo "[run] sweep: FALLO en micro_rows=$KLQAT_SWEEP_FAILED | resultados (mr:rc)=$KLQAT_SWEEP_RESULTS | omitidos, no se prueban tamanos mayores=${KLQAT_SWEEP_SKIPPED:-ninguno}"
    return 1
  fi
  echo "[run] sweep: OK | resultados (mr:rc)=$KLQAT_SWEEP_RESULTS | omitidos=ninguno"
  return 0
}

klqat_probe_rc_is_infra() {
  # klqat_probe_rc_is_infra <rc>: 0 (verdadero) solo si rc == 2 (error de configuracion/import/entradas del entrenador: NO es un resultado de memoria).
  # rc 1 (OOM no capturado durante un paso) y rc 3 (fallo de gate) son DATOS del barrido.
  [ "${1:-}" = "2" ]
}

if [ "${KLQAT_SOURCE_ONLY:-0}" = "1" ]; then return 0 2>/dev/null || exit 0; fi

set -uo pipefail
cd "$(dirname "$0")"
PHASE="${PHASE:-gate}"
OUT="${OUT_DIR:-/opt/train/out}/klqat"
mkdir -p "$OUT" /opt/train/work
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 HF_HOME=/opt/train/hf TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
IN=/opt/train/in
SIZE="${SIZE:-2b}"
case "$SIZE" in 2b|4b) ;; *) echo "[run] FALLO: SIZE=$SIZE no es 2b|4b"; exit 1;; esac
OPTIMIZER="${OPTIMIZER:-$([ "$SIZE" = 4b ] && echo adamw8bit || echo adamw_torch_fused)}"
case "$OPTIMIZER" in adamw_torch_fused|adamw8bit) ;; *) echo "[run] FALLO: OPTIMIZER=$OPTIMIZER no es adamw_torch_fused|adamw8bit"; exit 1;; esac
echo "[run] optimizer: $OPTIMIZER (SIZE=$SIZE)"
MODEL=/opt/train/in/model/qwen35_${SIZE}_n3a1_stage
DATA=/opt/train/in/data
echo "[run] inicio PHASE=${PHASE} | uptime=$(cut -d. -f1 /proc/uptime)s | MAX_MINUTES=${MAX_MINUTES:-?} | $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python --version

# --- entradas
for f in T.gguf S_rot.gguf tokenizer.json parity_report.json; do [ -f "$MODEL/$f" ] || { echo "[run] FALLO: falta $MODEL/$f (run.ps1 -Job klqat -Stage)"; exit 1; }; done
for f in train_ids.npy heldout_ids.npy ood_ids.npy data_manifest.json; do [ -f "$DATA/$f" ] || { echo "[run] FALLO: falta $DATA/$f"; exit 1; }; done
python - <<'PY' || { echo "[run] FALLO: el bundle no coincide con bundle_manifest.json"; exit 1; }
import hashlib, json, pathlib
m = json.loads(pathlib.Path("bundle_manifest.json").read_text())
bad = [f for f, h in m["files"].items() if hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest() != h]
assert not bad, bad
print("bundle OK:", len(m["files"]), "ficheros")
PY
python - <<'PY' || { echo "[run] FALLO: torch distinto de 2.14.1+cu126 o sin CUDA"; exit 1; }
import torch
assert torch.__version__ == "2.14.1+cu126", torch.__version__
assert torch.cuda.is_available()
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
PY
pip install -q -r requirements.txt || { echo "[run] pip fallo, reintento"; sleep 5; pip install -q -r requirements.txt; } || { echo "[run] FALLO pip"; exit 1; }
python -m pip freeze | grep -iE "^(torch|transformers|safetensors|numpy|gguf|flash-linear|fla-core|triton|einops|huggingface|tokenizers|bitsandbytes)" > "$OUT/env_freeze.txt"
cat "$OUT/env_freeze.txt"
python - <<'PY' || { echo "[run] FALLO: torch distinto de 2.14.1+cu126 o sin CUDA tras pip install (el resolver cambio torch)"; exit 1; }
import torch
assert torch.__version__ == "2.14.1+cu126", torch.__version__
assert torch.cuda.is_available()
print("torch tras pip", torch.__version__, "cuda", torch.version.cuda)
PY
if [ "$OPTIMIZER" = "adamw8bit" ]; then
  grep -qxF "bitsandbytes==0.50.2" "$OUT/env_freeze.txt" || { echo "[run] FALLO: OPTIMIZER=adamw8bit pero env_freeze.txt no contiene bitsandbytes==0.50.2"; exit 1; }
  python - <<'PY' || exit 1
import sys
try:
    import torch
    import bitsandbytes
    from bitsandbytes.optim import AdamW8bit
    p = torch.nn.Parameter(torch.randn(8192, device="cuda", dtype=torch.float32))
    before = p.detach().clone()
    p.grad = torch.randn_like(p)
    opt = AdamW8bit([p], lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, min_8bit_size=4096)
    opt.step()
    torch.cuda.synchronize()
    assert bool(torch.isfinite(p.detach()).all()), "parametro no finito tras un paso de AdamW8bit"
    assert not torch.equal(p.detach(), before), "el parametro no cambio tras un paso de AdamW8bit"
    print("[run] bitsandbytes AdamW8bit OK:", getattr(bitsandbytes, "__version__", "?"))
except Exception as e:  # noqa: BLE001
    print("[run] FALLO: bitsandbytes AdamW8bit no funciona en este contenedor:", type(e).__name__, e)
    sys.exit(1)
PY
fi
python -c "import fla, gguf; print('fla', getattr(fla, '__version__', '?'), '| gguf ok')" || { echo "[run] FALLO: fla/gguf no importan"; exit 1; }
echo "[run] entorno listo | uptime=$(cut -d. -f1 /proc/uptime)s"

ELAPSED_MIN=$(( $(cut -d. -f1 /proc/uptime) / 60 ))
WINDOW=$(( ${MAX_MINUTES:-60} - ELAPSED_MIN - 8 ))   # 8 min de margen para exportar y subir
[ "$WINDOW" -lt 5 ] && { echo "[run] FALLO: solo quedan ${WINDOW} min de ventana"; exit 1; }
echo "[run] ventana de entrenamiento: ${WINDOW} min"
EMBD_MODE="${EMBD_MODE:-$([ "$SIZE" = 4b ] && echo scales || echo full)}"
# CKPT_EVERY: resume.pt periodico (atomico) cada N pasos. Defecto: 100 en PHASE=train con SIZE=4b; 1000000 (= nunca) en PHASE=gate o SIZE=2b.
if [ "$PHASE" != "gate" ] && [ "$SIZE" = "4b" ]; then CKPT_EVERY="${CKPT_EVERY:-100}"; else CKPT_EVERY="${CKPT_EVERY:-1000000}"; fi
case "$CKPT_EVERY" in
  ''|*[!0-9]*) echo "[run] FALLO: CKPT_EVERY='$CKPT_EVERY' no es un entero positivo"; exit 1;;
esac
[ "$((10#$CKPT_EVERY))" -gt 0 ] || { echo "[run] FALLO: CKPT_EVERY='$CKPT_EVERY' no es un entero positivo"; exit 1; }
CKPT_EVERY="$((10#$CKPT_EVERY))"
echo "[run] ckpt-every: $CKPT_EVERY"
python klqat_train.py estimate --size "$SIZE" --embd-mode "$EMBD_MODE" --micro-rows "${MICRO_ROWS:-4}" > "$OUT/estimate_${SIZE}.json" 2>"$OUT/estimate_${SIZE}.err" || true

COMMON=(--teacher-gguf "$MODEL/T.gguf" --student-gguf "$MODEL/S_rot.gguf" --data "$DATA" --out "$OUT" --device cuda --dtype bf16 --gdn-backend fla
        --require-gpu --require-fla --embd-mode "$EMBD_MODE" --rows "${ROWS:-32}" --micro-rows "${MICRO_ROWS:-4}" --steps "${STEPS:-400}" --max-minutes "$WINDOW"
        --rate-eur-h 2.8665 --max-eur "${TRAIN_MAX_EUR:-1.0}" --ckpt-every "$CKPT_EVERY" --optimizer "$OPTIMIZER" --eval-batch "${MICRO_ROWS:-4}")
STATE="${KEEP_STATE:-full}"; [ "$PHASE" = "gate" ] && STATE="${KEEP_STATE:-none}"      # la sonda de la Tanda 0 no guarda estado salvo que se pida
[ "${KEEP_LATENT:-}" = "1" ] && STATE=lite; [ "${KEEP_LATENT:-}" = "0" ] && STATE=none
case "$STATE" in lite|full|none) ;; *) echo "[run] FALLO: KEEP_STATE=$STATE no es lite|full|none"; exit 1;; esac
[ "$STATE" != "full" ] && COMMON+=(--resume-lite)      # lite y none: sin estado del optimizador (lo que se guarde sale ~3x mas pequeno)
if [ "${USE_RESUME:-0}" = "1" ]; then
  [ -f "$IN/resume/resume.pt" ] || { echo "[run] FALLO: USE_RESUME=1 pero no hay $IN/resume/resume.pt (run.ps1 -PromoteState)"; exit 1; }
  COMMON+=(--resume-from "$IN/resume/resume.pt")
  echo "[run] continuando desde $IN/resume/resume.pt"
fi
if [ "$PHASE" = "gate" ]; then
  python klqat_train.py gate0 --out "$OUT" --device cuda --gdn-backend fla --require-fla || { RC=$?; echo "[run] gate0 rc=$RC"; exit $RC; }
  if [ -n "${MICRO_SWEEP:-}" ]; then
    klqat_probe_one() {
      # callback de klqat_run_sweep: UNA sonda (--probe) con micro_rows=$1 en $OUT/sweep_mr$1; devuelve el rc del entrenador.
      local MR="$1" SW PRC
      SW="$OUT/sweep_mr$MR"; mkdir -p "$SW"
      echo "[run] sonda micro_rows=$MR | uptime=$(cut -d. -f1 /proc/uptime)s"
      python klqat_train.py train "${COMMON[@]}" --out "$SW" --micro-rows "$MR" --eval-batch "$MR" --probe --max-steps-this-run "${PROBE_STEPS:-6}" --eval-every 1000000 --full-eval-every 1000000 ${EXTRA_ARGS:-}
      PRC=$?
      if klqat_probe_rc_is_infra "$PRC"; then echo "[run] sonda micro_rows=$MR termino con rc=$PRC (error de configuracion/import/entradas: NO es un resultado de memoria)";
      elif [ "$PRC" -ne 0 ]; then echo "[run] sonda micro_rows=$MR termino con rc=$PRC (OOM o fallo de gate; NO se prueban tamanos mayores)"; fi
      rm -f "$SW"/pack_*.safetensors "$SW"/resume.pt
      nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed "s/^/[run] nvidia-smi tras sonda $MR: /"
      return "$PRC"
    }
    klqat_run_sweep "$MICRO_SWEEP" klqat_probe_one; SWEEP_RC=$?
    if [ "$SWEEP_RC" -eq 2 ]; then echo "[run] FALLO: MICRO_SWEEP='$MICRO_SWEEP' no es valido"; exit 1; fi
    SWEEP_ORDER="$(klqat_sweep_order "$MICRO_SWEEP" 2>/dev/null | tr '\n' ' ')"
    SWEEP_ORDER="$SWEEP_ORDER" SWEEP_RESULTS="$KLQAT_SWEEP_RESULTS" SWEEP_FAILED="$KLQAT_SWEEP_FAILED" SWEEP_SKIPPED="$KLQAT_SWEEP_SKIPPED" python - "$OUT/sweep_summary.json" <<'PY' || echo "[run] AVISO: no se pudo escribir sweep_summary.json"
import json, os, sys
env = os.environ
results = []
for item in env.get("SWEEP_RESULTS", "").split():
    mr, rc = item.split(":")
    entry = {"micro_rows": int(mr), "rc": int(rc), "gate_status": None, "gate_reason": None, "oom": None}
    gpath = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "sweep_mr%d" % int(mr), "gate_minute2.json")
    if os.path.exists(gpath):
        try:
            with open(gpath, encoding="utf-8") as gfh:
                g = json.load(gfh)
            entry.update(gate_status=g.get("status"), gate_reason=g.get("reason"), oom=bool(g.get("oom", False)))
        except Exception:  # noqa: BLE001
            pass
    results.append(entry)
failed = env.get("SWEEP_FAILED", "").strip()
summary = {"order": [int(x) for x in env.get("SWEEP_ORDER", "").split()], "results": results,
           "failed": int(failed) if failed else None, "skipped": [int(x) for x in env.get("SWEEP_SKIPPED", "").split()]}
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=1)
print("[run] sweep_summary:", json.dumps(summary))
PY
    if [ -n "$KLQAT_SWEEP_FAILED" ]; then
      SWEEP_FAILED_RC="${KLQAT_SWEEP_RESULTS##*:}"      # el barrido se detiene en el primer fallo: el ultimo resultado es el de la sonda fallida
      if klqat_probe_rc_is_infra "$SWEEP_FAILED_RC"; then
        echo "[run] FALLO DE INFRAESTRUCTURA (rc=$SWEEP_FAILED_RC) en micro_rows=$KLQAT_SWEEP_FAILED: NO es un resultado de memoria"
        exit 2
      fi
    fi
    echo "[run] sweep rc=$SWEEP_RC (un fallo de sonda es un DATO: la tanda termina con rc 0) | resumen en $OUT/sweep_summary.json"
    RC=0
  else
    python klqat_train.py train "${COMMON[@]}" --probe --max-steps-this-run "${PROBE_STEPS:-6}" --eval-every 1000000 --full-eval-every 1000000 ${EXTRA_ARGS:-}
  fi
else
  python klqat_train.py train "${COMMON[@]}" --with-gate0 --eval-every 25 --full-eval-every 100 ${EXTRA_ARGS:-}
fi
RC=$?
if [ "$RC" -eq 4 ]; then
  echo "[run] el entrenador termino con rc=4 (excepcion/OOM): ver final.json"      # resume.pt (ultimo checkpoint periodico), si existe, se conserva abajo
fi
if [ "$STATE" != "none" ] && [ -f "$OUT/resume.pt" ]; then
  # Estado de entrenamiento (el pack final solo guarda niveles ternarios + escalas). Se renombra para que NO case con el filtro "*.pt" de la subida y quede en el
  # bucket; -Fetch NO lo baja (salvo -All). Para continuar: run.ps1 -PromoteState y USE_RESUME=1. -ClearOut y -PurgeBucket se niegan a borrarlo sin -Force.
  N=$(python -c "import json,sys; d=json.load(open('$OUT/final.json')); r=d.get('resume_step'); print(d['step'] if r is None else r)" 2>/dev/null || echo unknown)
  mv "$OUT/resume.pt" "$OUT/state_${STATE}_step${N}.ptstate"
  echo "[run] estado guardado: state_${STATE}_step${N}.ptstate ($(du -h "$OUT/state_${STATE}_step${N}.ptstate" | cut -f1))"
else
  rm -f "$OUT/resume.pt"      # no se guarda
fi
echo "[run] klqat_train rc=${RC} | uptime=$(cut -d. -f1 /proc/uptime)s | $(date -u +%FT%TZ)"
ls -la "$OUT" | head -30
exit $RC
