#!/bin/bash
# Exp002 S4 (healing KL del alumno ~4 B): corre DENTRO del contenedor pytorch/pytorch@sha256:1262abc8... (cwd = bundle) en la H100 de Scaleway.
# Familia `exp002` (families/exp002.json). El tope duro y el borrado del servidor los hace cloud-init (watchdog + trap de salida).
# Entradas de `run.ps1 -Job klqat -Stage`: /opt/train/in/model/student_B/ (alumno + keep_ids.json) y /opt/train/in/data/ (train/ y heldout/).
# El profesor (16,9 GiB, público, Apache-2.0) se baja de HF en la propia instancia, fijado por revisión y SHA256.
#   PHASE=gate  -> gate0 (modelos diminutos en CUDA) + una sonda por cada micro_rows de MICRO_SWEEP: tok/s y pico de VRAM REALES.
#   PHASE=train -> una corrida con coseno de TOTAL_STEPS; para sola por tiempo, por euros o si no aprende.
# Variables: PHASE, MICRO_ROWS, MICRO_SWEEP, PROBE_STEPS, ROWS, TOTAL_STEPS, TRAIN_MAX_EUR, KEEP_STATE=full|none, USE_RESUME=1, EXTRA_ARGS.
set -uo pipefail
cd "$(dirname "$0")"
PHASE="${PHASE:-gate}"
OUT="${OUT_DIR:-/opt/train/out}/klqat"
mkdir -p "$OUT" /opt/train/work
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 HF_HOME=/opt/train/hf TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
IN=/opt/train/in
STUDENT=$IN/model/student_B
DATA=$IN/data
REV=39a614cf71b5
SHA=b96c999fd1ec4b314f6c383331fdb76751b90d6ca3702cb4dc609aaec6aeb1b1
echo "[run] inicio exp002 PHASE=${PHASE} | uptime=$(cut -d. -f1 /proc/uptime)s | MAX_MINUTES=${MAX_MINUTES:-?} | $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

for f in config.json model.safetensors.index.json keep_ids.json materialize.json; do [ -f "$STUDENT/$f" ] || { echo "[run] FALLO: falta $STUDENT/$f"; exit 1; }; done
for f in train/train_manifest.json heldout/heldout_ids.npy data_verification.json; do [ -f "$DATA/$f" ] || { echo "[run] FALLO: falta $DATA/$f"; exit 1; }; done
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
pip install -q -r requirements_exp002.txt || { echo "[run] pip fallo, reintento"; sleep 5; pip install -q -r requirements_exp002.txt; } || { echo "[run] FALLO pip"; exit 1; }
python -m pip freeze | grep -iE "^(torch|transformers|safetensors|tokenizers|numpy)" > "$OUT/env_freeze.txt"; cat "$OUT/env_freeze.txt"

python heal4b.py gate0 --out "$OUT/gate0" || { RC=$?; echo "[run] gate0 rc=$RC"; exit $RC; }
echo "[run] gate0 OK | uptime=$(cut -d. -f1 /proc/uptime)s; bajando el profesor"
TEACHER=/opt/train/teacher
python - <<PY || { echo "[run] FALLO: descarga del profesor"; exit 1; }
import hashlib
from huggingface_hub import snapshot_download
snapshot_download("openeurollm/prelude-base", revision="$REV", local_dir="$TEACHER",
                  allow_patterns=["config.json", "model.safetensors", "tokenizer*", "special_tokens_map.json"])
h = hashlib.sha256()
with open("$TEACHER/model.safetensors", "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
assert h.hexdigest() == "$SHA", "SHA256 del profesor distinto"
print("profesor OK")
PY
export HF_HUB_OFFLINE=1
echo "[run] profesor listo | uptime=$(cut -d. -f1 /proc/uptime)s"

ELAPSED_MIN=$(( $(cut -d. -f1 /proc/uptime) / 60 ))
WINDOW=$(( ${MAX_MINUTES:-60} - ELAPSED_MIN - 15 ))   # 15 min de margen: evaluacion final, guardado (~25 GB) y subida
[ "$WINDOW" -lt 5 ] && { echo "[run] FALLO: solo quedan ${WINDOW} min de ventana"; exit 1; }
COMMON=(--teacher "$TEACHER" --student "$STUDENT" --keep-ids "$STUDENT/keep_ids.json" --data "$DATA" --device cuda
        --rows "${ROWS:-32}" --max-minutes "$WINDOW" --rate-eur-h 2.8665 --max-eur "${TRAIN_MAX_EUR:-1.0}")

if [ "$PHASE" = "gate" ]; then
  for MR in ${MICRO_SWEEP:-4}; do
    SW="$OUT/sweep_mr$MR"; mkdir -p "$SW"
    echo "[run] sonda micro_rows=$MR | uptime=$(cut -d. -f1 /proc/uptime)s"
    python heal4b.py train "${COMMON[@]}" --out "$SW" --micro-rows "$MR" --probe "${PROBE_STEPS:-5}" --min-tok-s 0 --eval-every 1000000 ${EXTRA_ARGS:-} \
      || echo "[run] sonda micro_rows=$MR terminó con rc=$? (OOM u otro fallo; se sigue con la siguiente)"
    rm -f "$SW"/pack_*.safetensors "$SW"/resume.pt
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed "s/^/[run] nvidia-smi tras sonda $MR: /"
  done
  echo '{"rule": "probe_done", "exit_code": 0, "export": null}' > "$OUT/final.json"
  exit 0
fi

RESUME=()
if [ "${USE_RESUME:-0}" = "1" ]; then
  [ -f "$IN/resume/resume.pt" ] || { echo "[run] FALLO: USE_RESUME=1 pero no hay $IN/resume/resume.pt (run.ps1 -PromoteState)"; exit 1; }
  mkdir -p /opt/train/work/resume && mv "$IN/resume/resume.pt" /opt/train/work/resume/resume.pt
  RESUME=(--resume /opt/train/work/resume)
fi
python heal4b.py train "${COMMON[@]}" --out "$OUT" --micro-rows "${MICRO_ROWS:-4}" --total-steps "${TOTAL_STEPS:-1000}" --steps "${TOTAL_STEPS:-1000}" \
  --eval-every 100 --ckpt-every 250 "${RESUME[@]}" ${EXTRA_ARGS:-}
RC=$?
STATE="${KEEP_STATE:-full}"
if [ "$STATE" != "none" ] && [ -f "$OUT/resume.pt" ]; then
  # Se renombra para que NO case con el filtro "*.pt" de la subida y quede en el bucket (-Fetch no lo baja salvo -All).
  N=$(python -c "import json; print(json.load(open('$OUT/final.json'))['steps'])" 2>/dev/null || echo unknown)
  mv "$OUT/resume.pt" "$OUT/state_${STATE}_step${N}.ptstate"
  echo "[run] estado guardado: state_${STATE}_step${N}.ptstate ($(du -h "$OUT/state_${STATE}_step${N}.ptstate" | cut -f1))"
else
  rm -f "$OUT/resume.pt"
fi
echo "[run] heal4b rc=${RC} | uptime=$(cut -d. -f1 /proc/uptime)s | $(date -u +%FT%TZ)"
ls -la "$OUT" | head -30
exit $RC
