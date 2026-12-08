#!/bin/bash
# KL-QAT N3A-1.5 de Gemma 4 E2B: corre DENTRO del contenedor pytorch/pytorch@sha256:1262abc8... (cwd = bundle) en la VM H100 de Scaleway. Familia `gemma4` (families/gemma4.json).
# El tope duro y el borrado del servidor los hace cloud-init (watchdog a MAX_MINUTES + trap de salida); este script no debe colgarse.
# Entradas subidas por `run.ps1 -Job klqat -Stage` (tfvars con `# model_family = gemma4`): /opt/train/in/model/gemma4_${SIZE}_klqat_stage/{T.gguf,S_rot.gguf,stage_report.json}
# y /opt/train/in/data. Sin fla ni Triton: Gemma 4 no tiene capas gated-DeltaNet.
#   PHASE=gate  -> Tanda 0: gate0 (modelo sintetico en CUDA) + una SONDA por cada micro_rows de MICRO_SWEEP (`--probe`: PROBE_STEPS pasos, mide tok/s y pico de VRAM REALES
#                  con el estado de Adam alojado; sin evaluacion del paso 0, sin resume.pt ni pack). Un fallo (OOM) de una sonda no aborta las demas.
#   PHASE=train -> Tanda 1: UNA corrida (sin --resume-from) de STEPS pasos con el cosine completo (--with-gate0 delante).
# Variables (las fija train_command en el tfvars): SIZE (e2b), PHASE, STEPS, ROWS, MICRO_ROWS, MICRO_SWEEP, PROBE_STEPS, TRAIN_MAX_EUR, EXTRA_ARGS,
#   KEEP_STATE=lite|full|none (defecto full en train, none en gate; lite = latentes fp32 + escalas ~7,4 GiB, full = con Adam ~22 GiB), USE_RESUME=1.
set -uo pipefail
cd "$(dirname "$0")"
PHASE="${PHASE:-gate}"
OUT="${OUT_DIR:-/opt/train/out}/klqat"
mkdir -p "$OUT" /opt/train/work
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 HF_HOME=/opt/train/hf TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
IN=/opt/train/in
SIZE="${SIZE:-e2b}"
case "$SIZE" in e2b) ;; *) echo "[run] FALLO: SIZE=$SIZE no es e2b"; exit 1;; esac
MODEL=/opt/train/in/model/gemma4_${SIZE}_klqat_stage
DATA=/opt/train/in/data
echo "[run] inicio gemma4 PHASE=${PHASE} | uptime=$(cut -d. -f1 /proc/uptime)s | MAX_MINUTES=${MAX_MINUTES:-?} | $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python --version

# --- entradas
for f in T.gguf S_rot.gguf stage_report.json; do [ -f "$MODEL/$f" ] || { echo "[run] FALLO: falta $MODEL/$f (run.ps1 -Job klqat -Stage)"; exit 1; }; done
for f in train_ids.npy heldout_ids.npy ood_ids.npy data_manifest.json; do [ -f "$DATA/$f" ] || { echo "[run] FALLO: falta $DATA/$f"; exit 1; }; done
python - <<'PY' || { echo "[run] FALLO: stage_report.json no marca pass=true"; exit 1; }
import json
r = json.load(open("/opt/train/in/model/gemma4_e2b_klqat_stage/stage_report.json"))
assert r.get("pass") is True, r.get("errors")
print("stage_report OK:", r["decoder_linears"], "lineales | base Hadamard", r["hadamard"]["block"], r["hadamard"]["sign_widths"])
PY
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
pip install -q -r requirements_gemma4.txt || { echo "[run] pip fallo, reintento"; sleep 5; pip install -q -r requirements_gemma4.txt; } || { echo "[run] FALLO pip"; exit 1; }
python -m pip freeze | grep -iE "^(torch|safetensors|numpy|gguf|triton)" > "$OUT/env_freeze.txt"
cat "$OUT/env_freeze.txt"
python -c "import gguf, safetensors; print('gguf ok | safetensors ok')" || { echo "[run] FALLO: gguf/safetensors no importan"; exit 1; }
echo "[run] entorno listo | uptime=$(cut -d. -f1 /proc/uptime)s"

ELAPSED_MIN=$(( $(cut -d. -f1 /proc/uptime) / 60 ))
WINDOW=$(( ${MAX_MINUTES:-60} - ELAPSED_MIN - 8 ))   # 8 min de margen para exportar y subir
[ "$WINDOW" -lt 5 ] && { echo "[run] FALLO: solo quedan ${WINDOW} min de ventana"; exit 1; }
echo "[run] ventana de entrenamiento: ${WINDOW} min"
python gemma4_klqat_train.py estimate --gguf "$MODEL/T.gguf" --micro-rows "${MICRO_ROWS:-2}" > "$OUT/estimate_${SIZE}.json" 2>"$OUT/estimate_${SIZE}.err" || true

COMMON=(--teacher-gguf "$MODEL/T.gguf" --student-gguf "$MODEL/S_rot.gguf" --data "$DATA" --out "$OUT" --device cuda --require-gpu
        --rows "${ROWS:-32}" --micro-rows "${MICRO_ROWS:-2}" --steps "${STEPS:-400}" --max-minutes "$WINDOW"
        --rate-eur-h 2.8665 --max-eur "${TRAIN_MAX_EUR:-1.0}" --ckpt-every 1000000)
STATE="${KEEP_STATE:-full}"; [ "$PHASE" = "gate" ] && STATE="${KEEP_STATE:-none}"
case "$STATE" in lite|full|none) ;; *) echo "[run] FALLO: KEEP_STATE=$STATE no es lite|full|none"; exit 1;; esac
[ "$STATE" != "full" ] && COMMON+=(--resume-lite)
if [ "${USE_RESUME:-0}" = "1" ]; then
  [ -f "$IN/resume/resume.pt" ] || { echo "[run] FALLO: USE_RESUME=1 pero no hay $IN/resume/resume.pt (run.ps1 -PromoteState)"; exit 1; }
  COMMON+=(--resume-from "$IN/resume/resume.pt")
  echo "[run] continuando desde $IN/resume/resume.pt"
fi
if [ "$PHASE" = "gate" ]; then
  python gemma4_klqat_train.py gate0 --out "$OUT" --device cuda || { RC=$?; echo "[run] gate0 rc=$RC"; exit $RC; }
  for MR in ${MICRO_SWEEP:-${MICRO_ROWS:-2}}; do
    SW="$OUT/sweep_mr$MR"; mkdir -p "$SW"
    echo "[run] sonda micro_rows=$MR | uptime=$(cut -d. -f1 /proc/uptime)s"
    python gemma4_klqat_train.py train "${COMMON[@]}" --out "$SW" --micro-rows "$MR" --probe --max-steps-this-run "${PROBE_STEPS:-5}" --eval-every 1000000 --full-eval-every 1000000 ${EXTRA_ARGS:-} \
      || echo "[run] sonda micro_rows=$MR terminó con rc=$? (OOM u otro fallo; se continua con la siguiente)"
    rm -f "$SW"/pack_*.safetensors "$SW"/resume.pt
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed "s/^/[run] nvidia-smi tras sonda $MR: /"
  done
  RC=0
else
  python gemma4_klqat_train.py train "${COMMON[@]}" --with-gate0 --eval-every 25 --full-eval-every 100 ${EXTRA_ARGS:-}
fi
RC=$?
if [ "$STATE" != "none" ] && [ -f "$OUT/resume.pt" ]; then
  # Estado de entrenamiento: se renombra para que NO case con el filtro "*.pt" de la subida y quede en el bucket (-Fetch no lo baja salvo -All).
  N=$(python -c "import json; print(json.load(open('$OUT/final.json'))['step'])" 2>/dev/null || echo unknown)
  mv "$OUT/resume.pt" "$OUT/state_${STATE}_step${N}.ptstate"
  echo "[run] estado guardado: state_${STATE}_step${N}.ptstate ($(du -h "$OUT/state_${STATE}_step${N}.ptstate" | cut -f1))"
else
  rm -f "$OUT/resume.pt"
fi
echo "[run] gemma4_klqat_train rc=${RC} | uptime=$(cut -d. -f1 /proc/uptime)s | $(date -u +%FT%TZ)"
ls -la "$OUT" | head -30
exit $RC
