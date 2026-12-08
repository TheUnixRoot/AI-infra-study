#!/bin/bash
# KL-QAT N3A-1 (Qwen3.5-2B o 4B, SIZE=2b|4b): corre DENTRO del contenedor pytorch/pytorch@sha256:1262abc8... (cwd = bundle) en la VM H100 de Scaleway.
# El tope duro y el borrado del servidor los hace cloud-init (watchdog a MAX_MINUTES + trap de salida); este script no debe colgarse.
# Entradas subidas por `run.ps1 -Job klqat -Stage`: /opt/train/in/model/qwen35_${SIZE}_n3a1_stage/{T.gguf,S_rot.gguf,tokenizer.json,parity_report.json} y /opt/train/in/data.
#   PHASE=gate  -> Tanda 0: gate0 (con paridad fla-vs-torch en GPU) + sonda de entrenamiento de PROBE_STEPS pasos (mide tok/s y VRAM reales; no entrena de verdad).
#   PHASE=train -> Tanda 1: UNA sola corrida (sin --resume-from) de STEPS pasos con el cosine completo; sin resume.pt periodico.
# Variables (las fija train_command en el tfvars): SIZE (2b por defecto; 4b usa --embd-mode scales salvo EMBD_MODE), PHASE, STEPS, ROWS, MICRO_ROWS, PROBE_STEPS, TRAIN_MAX_EUR, EXTRA_ARGS.
#   MICRO_SWEEP="4 8 16" (solo PHASE=gate): tras el gate0, una sonda de PROBE_STEPS pasos por cada micro_rows (cada una en $OUT/sweep_mr<N>/, un fallo por OOM no aborta el resto; se borran packs y resume.pt de cada sonda).
#   KEEP_STATE=lite|full|none (defecto FULL, decision del usuario 2026-12-07): estado de entrenamiento que se CONSERVA en el bucket (out/<tanda>/klqat/state_<modo>_step<N>.ptstate, sin descargarlo a casa).
#       lite = latentes fp32 + escalas, sin Adam (~9 GiB en 2B); full = con Adam (~27 GiB en 2B, continuacion exacta); none = no guardar.
#       (KEEP_LATENT=1 se sigue aceptando = lite; KEEP_LATENT=0 = none.) Promover para continuar: run.ps1 -PromoteState; luego USE_RESUME=1.
#   USE_RESUME=1: si existe /opt/train/in/resume/resume.pt (input/resume/ del bucket) el entrenador continua con --resume-from.
set -uo pipefail
cd "$(dirname "$0")"
PHASE="${PHASE:-gate}"
OUT="${OUT_DIR:-/opt/train/out}/klqat"
mkdir -p "$OUT" /opt/train/work
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 HF_HOME=/opt/train/hf TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
IN=/opt/train/in
SIZE="${SIZE:-2b}"
case "$SIZE" in 2b|4b) ;; *) echo "[run] FALLO: SIZE=$SIZE no es 2b|4b"; exit 1;; esac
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
python -m pip freeze | grep -iE "^(torch|transformers|safetensors|numpy|gguf|flash-linear|fla-core|triton|einops|huggingface|tokenizers)" > "$OUT/env_freeze.txt"
cat "$OUT/env_freeze.txt"
python -c "import fla, gguf; print('fla', getattr(fla, '__version__', '?'), '| gguf ok')" || { echo "[run] FALLO: fla/gguf no importan"; exit 1; }
echo "[run] entorno listo | uptime=$(cut -d. -f1 /proc/uptime)s"

ELAPSED_MIN=$(( $(cut -d. -f1 /proc/uptime) / 60 ))
WINDOW=$(( ${MAX_MINUTES:-60} - ELAPSED_MIN - 8 ))   # 8 min de margen para exportar y subir
[ "$WINDOW" -lt 5 ] && { echo "[run] FALLO: solo quedan ${WINDOW} min de ventana"; exit 1; }
echo "[run] ventana de entrenamiento: ${WINDOW} min"
EMBD_MODE="${EMBD_MODE:-$([ "$SIZE" = 4b ] && echo scales || echo full)}"
python klqat_train.py estimate --size "$SIZE" --embd-mode "$EMBD_MODE" --micro-rows "${MICRO_ROWS:-4}" > "$OUT/estimate_${SIZE}.json" 2>"$OUT/estimate_${SIZE}.err" || true

COMMON=(--teacher-gguf "$MODEL/T.gguf" --student-gguf "$MODEL/S_rot.gguf" --data "$DATA" --out "$OUT" --device cuda --dtype bf16 --gdn-backend fla
        --require-gpu --require-fla --embd-mode "$EMBD_MODE" --rows "${ROWS:-32}" --micro-rows "${MICRO_ROWS:-4}" --steps "${STEPS:-400}" --max-minutes "$WINDOW"
        --rate-eur-h 2.8665 --max-eur "${TRAIN_MAX_EUR:-1.0}" --ckpt-every 1000000)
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
    for MR in $MICRO_SWEEP; do
      SW="$OUT/sweep_mr$MR"; mkdir -p "$SW"
      echo "[run] sonda micro_rows=$MR | uptime=$(cut -d. -f1 /proc/uptime)s"
      python klqat_train.py train "${COMMON[@]}" --out "$SW" --micro-rows "$MR" --max-steps-this-run "${PROBE_STEPS:-6}" --eval-every 1000000 --full-eval-every 1000000 ${EXTRA_ARGS:-}         || echo "[run] sonda micro_rows=$MR terminó con rc=$? (OOM u otro fallo; se continua con la siguiente)"
      rm -f "$SW"/pack_*.safetensors "$SW"/resume.pt
      nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed "s/^/[run] nvidia-smi tras sonda $MR: /"
    done
    RC=0
  else
    python klqat_train.py train "${COMMON[@]}" --max-steps-this-run "${PROBE_STEPS:-6}" --eval-every 1000000 --full-eval-every 1000000 ${EXTRA_ARGS:-}
  fi
else
  python klqat_train.py train "${COMMON[@]}" --with-gate0 --eval-every 25 --full-eval-every 100 ${EXTRA_ARGS:-}
fi
RC=$?
if [ "$STATE" != "none" ] && [ -f "$OUT/resume.pt" ]; then
  # Estado de entrenamiento (el pack final solo guarda niveles ternarios + escalas). Se renombra para que NO case con el filtro "*.pt" de la subida y quede en el
  # bucket; -Fetch NO lo baja (salvo -All). Para continuar: run.ps1 -PromoteState y USE_RESUME=1. -ClearOut y -PurgeBucket se niegan a borrarlo sin -Force.
  N=$(python -c "import json,sys; print(json.load(open('$OUT/final.json'))['step'])" 2>/dev/null || echo unknown)
  mv "$OUT/resume.pt" "$OUT/state_${STATE}_step${N}.ptstate"
  echo "[run] estado guardado: state_${STATE}_step${N}.ptstate ($(du -h "$OUT/state_${STATE}_step${N}.ptstate" | cut -f1))"
else
  rm -f "$OUT/resume.pt"      # no se guarda
fi
echo "[run] klqat_train rc=${RC} | uptime=$(cut -d. -f1 /proc/uptime)s | $(date -u +%FT%TZ)"
ls -la "$OUT" | head -30
exit $RC
