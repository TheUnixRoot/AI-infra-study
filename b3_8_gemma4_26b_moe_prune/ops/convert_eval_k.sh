#!/usr/bin/env bash
# Diagnostico offline (0 EUR): K<K> podado (HF safetensors) -> GGUF BF16 (convertidor upstream) -> Q4_0 (llama-quantize oficial, Docker) -> PPL con llama-perplexity (ppl_eval.py, Docker aislado).
# Uso: bash convert_eval_k.sh 37
set -u
K="${1:?K}"
R=/d/APPS/AI-infra-study
export PYTHONUTF8=1 TMP=D:/APPS/AI-infra-study/b3_1_hadamard_bonsai/.tmp TEMP=D:/APPS/AI-infra-study/b3_1_hadamard_bonsai/.tmp CUDA_VISIBLE_DEVICES=-1
SRC="D:/APPS/AI-infra-study/infra/scaleway-train/results/moegemma4/klqat/K$K/pruned"
G="$R/b3_8_gemma4_26b_moe_prune/models/gguf_t0"
CONV=$(ls $R/.tmp/llama_upstream/*/convert_hf_to_gguf.py | head -1)
echo "[$(date +%T)] convert K$K"
"$R/.venv/Scripts/python.exe" "$CONV" "$SRC" --outfile "$G/k${K}_bf16.gguf" --outtype bf16 || { echo "FALLO convert rc=$?"; exit 1; }
ls -l "$G/k${K}_bf16.gguf"
UP=/work/b3_1_hadamard_bonsai/.build/bin-upstream
echo "[$(date +%T)] quantize Q4_0"
docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=-1 --memory 8g -v "D:/APPS/AI-infra-study:/work" ai-infra-study:llama-cuda12.6 bash -lc "export LD_LIBRARY_PATH=$UP; $UP/llama-quantize /work/b3_8_gemma4_26b_moe_prune/models/gguf_t0/k${K}_bf16.gguf /work/b3_8_gemma4_26b_moe_prune/models/gguf_t0/k${K}_q4_0.gguf Q4_0" || { echo "FALLO quantize rc=$?"; exit 2; }
ls -l "$G/k${K}_q4_0.gguf"
echo "[$(date +%T)] ppl"
cd "$R/b3_8_gemma4_26b_moe_prune" && "$R/.venv/Scripts/python.exe" ppl_eval.py --gguf "$G/k${K}_q4_0.gguf" --tag "gemma4_26b_pruned_k${K}_unhealed_q4_0" || { echo "FALLO ppl rc=$?"; exit 3; }
echo "[$(date +%T)] FIN"
