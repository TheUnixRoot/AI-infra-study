#!/bin/bash
# Healing Nivel 1: corre DENTRO del contenedor pytorch/pytorch@sha256:1262abc8... (cwd = bundle) en la VM de Scaleway (H100).
# El tope duro y el borrado del servidor los hace cloud-init (watchdog a MAX_MINUTES + trap de salida); este script solo prepara y
# entrena, y NUNCA debe quedarse colgado. Entradas ya subidas por `run.ps1 -Stage`: /opt/train/in/model/... y /opt/train/in/data.
#   Gate 0 + entrenamiento van ENCADENADOS en un solo proceso (heal_n1.py --with-gate0): un Gate 0 fallido sale con codigo 3 y NO entrena.
set -uo pipefail
cd "$(dirname "$0")"
OUT="${OUT_DIR:-/opt/train/out}"
mkdir -p "$OUT/heal" /opt/train/work
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 HF_HOME=/opt/train/hf TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO   # sin kernels del Hub: con HF_HUB_OFFLINE=1 transformers fallaba en model.train() (Tanda 1, intento 1)
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1   # Python 3.12 del sistema (PEP 668)
MODEL=/opt/train/in/model/Qwen4-9B-v2-BF16
DATA=/opt/train/in/data
UP=$(cut -d. -f1 /proc/uptime)
echo "[run] inicio | uptime=${UP}s | MAX_MINUTES=${MAX_MINUTES:-165} | $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python --version

# --- entradas
[ -f "$MODEL/model.safetensors.index.json" ] || { echo "[run] FALLO: no hay modelo en $MODEL (falta run.ps1 -Stage)"; exit 1; }
for f in train_ids.npy heldout_ids.npy heldout_meta.json reference.json; do
  [ -f "$DATA/$f" ] || { echo "[run] FALLO: falta $DATA/$f"; exit 1; }
done

# --- entorno: torch/triton de la imagen; el resto fijado en requirements.txt
python - <<'PY' || { echo "[run] FALLO: torch distinto de 2.14.1+cu126 o sin CUDA"; exit 1; }
import torch
assert torch.__version__ == "2.14.1+cu126", torch.__version__
assert torch.cuda.is_available()
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
PY
pip install -q -r requirements.txt || { echo "[run] pip fallo, reintento"; sleep 5; pip install -q -r requirements.txt; } || { echo "[run] FALLO pip"; exit 1; }
python -m pip freeze | grep -iE "^(torch|transformers|safetensors|numpy|flash-linear|fla-core|triton|einops|huggingface|tokenizers)" > "$OUT/env_freeze.txt"
cat "$OUT/env_freeze.txt"
python -c "import fla, transformers; print('fla', getattr(fla, '__version__', '?'), '| transformers', transformers.__version__)" || { echo "[run] FALLO: fla no importa"; exit 1; }
echo "[run] entorno listo | uptime=$(cut -d. -f1 /proc/uptime)s"

# --- ventana de entrenamiento: lo que queda hasta MAX_MINUTES menos 15 min de margen (exportacion + subida), con tope de 130 min
ELAPSED_MIN=$(( $(cut -d. -f1 /proc/uptime) / 60 ))
TRAIN_MIN=$(( ${MAX_MINUTES:-165} - ELAPSED_MIN - 15 ))
[ "$TRAIN_MIN" -gt 130 ] && TRAIN_MIN=130
[ "$TRAIN_MIN" -lt 20 ] && { echo "[run] FALLO: solo quedan ${TRAIN_MIN} min de entrenamiento"; exit 1; }
echo "[run] ventana de entrenamiento: ${TRAIN_MIN} min"

python heal_n1.py train --model "$MODEL" --data "$DATA" --out "$OUT/heal" --work-dir /opt/train/work \
  --with-gate0 --require-gpu --require-fla --max-minutes "$TRAIN_MIN" --rate-eur-h 2.8665 --max-eur 6.5 \
  --rows 32 --micro-rows 8 --steps 364 --eval-every 25 --full-eval-every 100 --ckpt-every 100
RC=$?
echo "[run] heal_n1 rc=${RC} | uptime=$(cut -d. -f1 /proc/uptime)s | $(date -u +%FT%TZ)"
ls -la "$OUT/heal" | head -30
exit $RC
