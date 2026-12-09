#!/bin/bash
# Mini-diagnostico del forward de Gemma 4 26B-A4B en H100 (<=15 min): oficial (AutoModelForCausalLM.from_pretrained) vs harness (load_text_causal_lm) y eager/grouped_mm/batched_mm.
set -uo pipefail
cd "$(dirname "$0")"
OUT="${OUT_DIR:-/opt/train/out}/klqat/diag"
WORK=/opt/train/work
mkdir -p "$OUT" "$WORK"
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 HF_HOME=/opt/train/hf TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset HF_HUB_OFFLINE
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
IN=/opt/train/in
STAGE="$IN/model/moe26_stage"
DATA="$IN/data"
VERIFY_SHA="${VERIFY_SHA:-1}"
STAGES="$OUT/stages.jsonl"
now_min() { echo $(( $(cut -d. -f1 /proc/uptime) / 60 )); }
stage_begin() { STAGE_NAME="$1"; STAGE_T0=$(date +%s); echo "[diag] === $1 | uptime=$(cut -d. -f1 /proc/uptime)s | $(date -u +%FT%TZ)"; }
stage_end() { echo "{\"stage\":\"$STAGE_NAME\",\"rc\":$1,\"seconds\":$(( $(date +%s) - STAGE_T0 )),\"uptime_min\":$(now_min)}" >> "$STAGES"; }
finish() {
  echo "{\"phase\":\"diag\",\"rc\":$1,\"reason\":\"$2\",\"uptime_min\":$(now_min)}" > "$OUT/summary.json"
  echo "[diag] FIN rc=$1 ($2) | uptime=$(cut -d. -f1 /proc/uptime)s"
  ls -la "$OUT" | head -30
  exit "$1"
}

echo "[diag] inicio moe_gemma4_diag | uptime=$(cut -d. -f1 /proc/uptime)s | MAX_MINUTES=${MAX_MINUTES:-?} | $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python --version
[ -f "$STAGE/moe_stage_report.json" ] || finish 1 "falta moe_stage_report.json"
[ -f "$DATA/eval_wiki.txt" ] || finish 1 "falta eval_wiki.txt"
python - <<'PY' || finish 1 "bundle_manifest.json no coincide"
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
pip install -q -r requirements_moe_gemma4.txt || { sleep 5; pip install -q -r requirements_moe_gemma4.txt; } || { stage_end 1; finish 1 "pip"; }
python - <<'PY' || { stage_end 1; finish 1 "transformers != 5.26.0"; }
import torch, transformers
assert torch.__version__ == "2.14.1+cu126", torch.__version__
assert transformers.__version__ == "5.26.0", transformers.__version__
print("transformers", transformers.__version__, "OK")
PY
stage_end 0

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

stage_begin diag
python diag_26b_h100.py --model-dir "$WORK/orig" --wiki "$DATA/eval_wiki.txt" --out "$OUT/diag_report.json" --ctx 512 --chunks 2 --device cuda --dtype bf16
rc=$?; stage_end $rc
rm -rf "$WORK/orig"
[ "$rc" -eq 0 ] || finish "$rc" "diag_26b_h100.py fallo"
finish 0 "diagnostico completado -> diag_report.json"
