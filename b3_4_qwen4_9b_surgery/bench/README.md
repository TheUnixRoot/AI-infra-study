# Qwen4-9B-A3B · Cloud-Native L4 (24 GB) Benchmark Suite

Reproducible, checkpointed CLI suite to evaluate [`Theunixroot/Qwen4-9B-A3B`](https://huggingface.co/Theunixroot/Qwen4-9B-A3B) in native **BF16** on a single **NVIDIA L4 (24 GB VRAM)** without notebooks.

## 1. Model & Tokenizer Inspection Summary

Verified directly against Hugging Face (`Theunixroot/Qwen4-9B-A3B`):
- **Architecture:** `Qwen4MoeForCausalLM` (`model_type: "qwen4_moe_text"`), `transformers_version: "5.26.0.dev0"`, 40 layers (`3 × linear_attention` Gated DeltaNet + `1 × full_attention` Qwen Sparse Attention), `48` routed experts per layer (`num_experts_per_tok=8`), `hidden_size=2048`, `moe_intermediate_size=512`.
- **PLE n-gram table:** preserved & compacted (`ple_layer_ids=[2]`, `ngram_vocab_size_base=74000`, `split_ngram_parts=1`).
- **Tokenizer & Thinking Control:** root `tokenizer_config.json` maps `AutoTokenizer` to `tokenization_qwen4.Qwen4Tokenizer` (`trust_remote_code=True`, requires `tiktoken`). `Qwen4Tokenizer.apply_chat_template` natively accepts `enable_thinking=False` and `reasoning_effort="off"` (default `"high"`), closing `<think></think>` for bounded generative evaluation.
- **GGUF file in repo:** `Qwen4-9B-v3-Q4_K_M.gguf` (requires a `llama.cpp` build supporting `qwen4exp`).

## 2. Quickstart (Any Cloud GPU / Container)

### Step 1: Configure environment
```bash
cp .env.example .env
# Edit .env with HF_TOKEN (if needed) and optional SYNC_BACKEND / SYNC_DEST
bash setup.sh
source .venv/bin/activate
```

Optional Docker build:
```bash
docker build -t qwen4-9b-bench:cu126 .
```

### Step 2: Dry-run & Fast Smoke Test (`--smoke-limit 20`)
Verify config, VRAM guards, and the end-to-end pipeline in a few minutes before running the full suite:
```bash
python run_benchmarks.py --phase all --smoke-limit 20 --dry-run
python run_benchmarks.py --phase all --smoke-limit 20
```

### Step 3: Unattended Full Suite (`tmux` + Incremental Sync + Auto-Teardown)
```bash
./run_detached.sh --phase all --auto-shutdown
```

Run individual phases or tasks:
```bash
python run_benchmarks.py --phase 0                    # BF16 sanity prompts + L4 VRAM/tok/s telemetry
python run_benchmarks.py --phase 0 --bench-gguf       # Also run llama-bench on Q4_K_M GGUF
python run_benchmarks.py --phase 1                    # wikitext, arc_challenge, hellaswag, winogrande, boolq, piqa
python run_benchmarks.py --tasks mmlu,gsm8k,ifeval    # Phase 2 tasks
python run_benchmarks.py --phase all --force          # Ignore local/remote task checkpoints
```

### Step 4: Regenerate Publication Artifacts
```bash
python generate_report.py
# Outputs:
#   artifacts/model_card_benchmarks.md
#   artifacts/reddit_post_draft.md
```

If you have verified baseline scores for `Qwen/Qwen4-35B-A3B` in a JSON file (`{"benchmarks": {"mmlu": "...", ...}}`), pass `--baseline-json teacher_baseline.json` to include a side-by-side reference column.

## 3. Scaleway L4 Deployment (Budget <= 7 EUR)

See [`../../infra/scaleway-bench/README.md`](../../infra/scaleway-bench/README.md) for Terraform + PowerShell automation on Scaleway `L4-1-24G` (`0.7875 EUR/h` reference):
- **Smoke run (`qwen4_l4_smoke.tfvars`):** `max_minutes = 35` -> worst-case `~0.59 EUR`.
- **Full run (`qwen4_l4_full.tfvars`):** `max_minutes = 240` -> worst-case `~3.28 EUR`.
- Both runs include hard `max_eur` Terraform preconditions, Object Storage sync (`64 MiB` multipart chunks), and Scaleway API self-termination.

> **Note on `Qwen/Qwen4-35B-A3B` teacher comparison:** The full `Qwen4-35B-A3B` checkpoint is ~114 GB in BF16 (256 experts + 40.96 GB PLE table) and does **not** fit in 24 GB VRAM (nor a single 80 GB H100 without quantization/offloading). Only measured results or verified official baselines should appear in the comparison column.

## 4. Measured Results Summary (`Theunixroot/Qwen4-9B-A3B`, BF16)

- **`gpqa_diamond_zeroshot` (0-shot MC, 198 questions, local GTX 1050 `--backend layer_stream`, 0 EUR):** `29.29% ± 3.24%` (`acc_norm`, `1.19 GiB` peak VRAM, `2629.3 s`, [`results/gpqa_diamond_zeroshot/results.json`](results/gpqa_diamond_zeroshot/results.json)).
- **`gpqa_diamond_cot_zeroshot` (0-shot CoT, `enable_thinking=True`, `reasoning_effort="high"`, `max_gen_toks=32768`, `max_model_len=40960`, `L40S-1-48G` `vLLM 0.35.0`, `1815.96 s`):** `21.21% ± 2.91%` (`lm-eval` `flexible-extract`, `42/198`, [`results/gpqa_diamond_cot_zeroshot/results.json`](results/gpqa_diamond_cot_zeroshot/results.json)); offline format audit rescuing `\boxed{X}` (`147/198` responses) yields **`28.28%` (`56/198`)** vs `Qwen/Qwen4-35B-A3B` official **`86.9%`** ([`artifacts/gpqa_cot_format_audit.json`](artifacts/gpqa_cot_format_audit.json)).
- **Partial Phase 1 (`qwen4_l40s_vllm` on `L40S-1-48G` `vLLM 0.35.0`):** `wikitext` `24.38` word PPL (`97.84 s`, [`results/wikitext/results.json`](results/wikitext/results.json)) and `arc_challenge` 25-shot `45.05% ± 1.45%` `acc_norm` (`430.06 s`, [`results/arc_challenge/results.json`](results/arc_challenge/results.json)), plus 7 BF16 sanity prompts (`70.6–85.2 tok/s` single-stream, [`results/phase0_telemetry/sanity_prompts.json`](results/phase0_telemetry/sanity_prompts.json)).
