---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
datasets:
  - HuggingFaceFW/fineweb-edu
  - HuggingFaceFW/fineweb-2
  - HuggingFaceTB/finemath
  - allenai/tulu-3-sft-mixture
  - codeparrot/codeparrot-clean
  - m-a-p/CodeFeedback-Filtered-Instruction
  - open-r1/OpenR1-Math-220k
  - HuggingFaceH4/ultrachat_200k
tags:
  - qwen4
  - moe
  - pruned
  - healed
  - fine-tuned
  - bf16
  - gguf
---

# Qwen4-9B-A3B (v3, healed)

<!-- showcase:start -->
> **Part of the [Edge & MoE Compression Lab collection](https://huggingface.co/collections/Theunixroot/edge-and-moe-compression-lab-gtx-1050-and-low-budget-h100-6b17ede5715c776528152679)** · Code, scripts, raw measurements and the negative results: [`TheUnixRoot/AI-infra-study`](https://github.com/TheUnixRoot/AI-infra-study) on GitHub

**Same fp32 layer-by-layer harness for every column; 16 held-out chunks x 256 tokens (8 base + 8 extra EN). `Q4_K_M` battery: 12 greedy prompts.**

| | Teacher `Qwen4-35B-A3B` | v2 (pruned, zero-training) | **v3 healed (this repo)** |
| :-- | --: | --: | --: |
| Experts per layer | 256 | 48 | 48 |
| PPL, base 8 chunks | 6.92 | 20.77 (3.0x) | **10.30 (1.49x)** |
| PPL, all 16 chunks | 7.45 | 34.15 | **16.13 (2.17x)** |
| `Q4_K_M` battery: correct / loops | n/a | 6/12 / 4 | **10/12 / 0** |
| Size | n/a | n/a | BF16 16.8 GiB · `Q4_K_M` 5.2 GiB |
| Training cost | n/a | 0 | ≈ 4.6 EUR (1x H100, 84 min, 13.1 M tokens) |

Public BF16 benchmark evaluations (see below): `GPQA Diamond` 0-shot MC `29.29%` (`layer_stream`), `GPQA Diamond` 0-shot CoT with `enable_thinking=True` / `reasoning_effort="high"` (`L40S`, `vLLM`): `21.21%` `lm-eval` `flexible-extract` / `28.28%` with `\boxed{}` offline format rescue (vs `Qwen4-35B-A3B` official `86.9%`), `WikiText-2` PPL `24.38`, `ARC-Challenge` 25-shot `45.05%`. Needs a `llama.cpp` with the `qwen4exp` architecture (tested with ggml-org/llama.cpp `fda623a`).

```bash
./llama-cli -m Qwen4-9B-v3-Q4_K_M.gguf -rea off --temp 0 -n 128 -p "Return only a JSON object with keys city and country for Rome."
```
<!-- showcase:end -->


A compact **Mixture-of-Experts with 9.0B total parameters and ~3B active per token** (48 routed experts per layer, top-8 routing, 40 layers), derived from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) by structural expert pruning followed by a short healing fine-tune. All credit for the base model goes to the Qwen team; the Apache 2.0 license of the base model is kept.

Text-only (vision tower and MTP heads removed). Files: BF16 safetensors (5 shards, 16.8 GiB) and a `Q4_K_M` GGUF (5.2 GiB, `llama.cpp` architecture `qwen4exp`).

## Lineage

1. **`Qwen4-35B-A3B`** (teacher, 256 experts per layer).
2. **Zero-training 9B-A3B** (v2): 256 → 48 experts per layer with the REAP-total criterion, compact PLE n-gram table, no gradient steps. It is not coherent on its own and is kept for study in tag [`v2-zero-train`](https://huggingface.co/Theunixroot/Qwen4-9B-A3B/tree/v2-zero-train), which carries the pruning details and the comparisons.
3. **Healing, Level 1 (this model):** one H100 (Scaleway), **≈ 4.6 EUR**, 200 steps × 65,536 tokens = **13.1M tokens** (84 min). **712M trainable parameters** (7.9 %): the compact PLE table, PLE projections, routers, hyper-connections and norms, plus **LoRA r = 16 (α = 32)** on attention, DeltaNet, shared experts and the 48 fused experts, **merged into the BF16 weights**. Plain cross-entropy; the teacher was not used. Training data: 23.9M tokens of open data (EN 35 % / ES 20 % / code 20 % / `<think>` 20 % / chat 5 %), de-duplicated against the evaluation chunks.

## Results

Same fp32 layer-by-layer harness for every column; 16 held-out chunks × 256 tokens (8 base = 2 per domain, plus 8 extra EN). The local CPU evaluation of the merged BF16 checkpoint is the authoritative one.

| | Teacher 35B-A3B | v2 (zero-training) | **v3 (this model)** |
| :-- | --: | --: | --: |
| PPL, base 8 chunks | 6.92 | 20.77 (3.0×) | **10.30 (1.49×)** |
| PPL, all 16 chunks | 7.45 | 34.15 | **16.13 (2.17×)** |
| EN · ES · code · `<think>` (2 chunks each) | 12.7 · 11.6 · 3.36 · 4.64 | 74.8 · 32.7 · 14.1 · 5.38 | 37.3 · 18.4 · 7.52 · 2.18 |
| EN extra (8 chunks) | 8.01 | 56.2 | 25.3 (3.15×) |
| Q4_K_M, 12-prompt greedy battery: correct / loops | n/a | 6/12 / 4 | **10/12 / 0** |
| Coherence gate (PPL ≤ 2.5× teacher, ≥ 7/12, ≤ 2 loops) | n/a | fails | **passes** |

**Out-of-distribution check** (24 chunks × 256: WikiText-2 *test*, Spanish Wikipedia, CPython standard library; zero 32-token windows shared with the training data; no teacher number exists for this split):

| PPL | EN | ES | code | all 24 |
| :-- | --: | --: | --: | --: |
| v2 | 84.55 | 49.12 | 8.63 | 32.97 |
| **v3** | **33.33** | **19.59** | **4.75** | **14.58** |

**Instruct sanity** (5 short prompts, greedy, Q4_K_M): **4/5 correct** and all concise.

| Prompt | Output | |
| :-- | :-- | :-: |
| Who wrote *Don Quixote*? (one sentence) | "Don Quixote was written by William Quixote, a Spanish poet and writer." | ✗ |
| ¿Cuántos planetas tiene el sistema solar? | "El sistema solar tiene 8 planetas." | ✓ |
| JSON with keys `city`, `country` for Rome | `{"city": "Rome", "country": "Italy"}` | ✓ |
| Python function `is_even` | valid `def is_even(n): …` | ✓ |
| Eggs: need 4, have 2 | "…you need to buy two more eggs." | ✓ |

### Public Standard Benchmarks (BF16 Safetensors)

Measured in native `bfloat16` via the reproducible harness (`b3_4_qwen4_9b_surgery/bench/`): local 2 GB `GTX 1050` (`--backend layer_stream`, 0 EUR) and `NVIDIA L40S 48 GB` (`vLLM 0.35.0`, official Qwen4 Thinking Mode for `gpqa_diamond_cot_zeroshot`: `enable_thinking=True`, `reasoning_effort="high"`, `preserve_thinking=True`, `think_end_token="</think>"`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `max_gen_toks=32768`, `max_model_len=40960`):

| Benchmark | Setup / Backend | Metric | `Qwen4-9B-A3B` (BF16) | `Qwen4-35B-A3B` (Ref.) |
| :--- | :--- | :--- | ---: | ---: |
| `gpqa_diamond_zeroshot` (198) | 0-shot MC, `GTX 1050` `layer_stream` (`1.19 GiB` VRAM) | `acc_norm` | **29.29% ± 3.24%** | 86.9% (CoT) |
| `gpqa_diamond_cot_zeroshot` (198) | 0-shot CoT (`think=high`, `32K`), `L40S` `vLLM` | `lm-eval` `flexible-extract` | **21.21% ± 2.91%** (`42/198`) | **86.9%** |
| `gpqa_diamond_cot_zeroshot` (198) | Offline `\boxed{X}` / `(X)` format rescue | Exact Match | **28.28%** (`56/198`) | **86.9%** |
| `wikitext` (62) | 0-shot, `L40S` `vLLM` | `word_perplexity` | **24.38** | — |
| `arc_challenge` (1172) | 25-shot, `L40S` `vLLM` | `acc_norm` | **45.05% ± 1.45%** | — |

Format audit note: `Qwen4-9B-A3B` outputs `\boxed{X}` in `147/198` responses rather than `(X)`, causing `lm-eval`'s `strict-match` (`0.00%`) and `flexible-extract` (`52` `[invalid]`) to undercount relative to format-rescued `28.28%` (`5/198` char-repeat loops, `11/198` unextracted). Expect substantially weaker scientific reasoning than the unpruned 35B-A3B teacher.

## Limitations and methodological reservations

- **`<think>` perplexity (2.18) is below the teacher's (4.64).** A pruned model should not beat the 35B at modelling the same text. The likely cause is adaptation to the OpenR1 distribution and its chat template (20 % of the training mix; the template header and reasoning boilerplate are identical in the training documents and in the held-out `<think>` chunks). It is not evidence of better reasoning, and the gate's base-8 limit is met largely thanks to `<think>` and code.
- **The 16 gate chunks come from the same kinds of source as the training corpus** (no copied passages, but the same distributions). The out-of-distribution table above is the independent check and agrees in direction and size (0.44× v2's PPL, vs 0.50× on base 8), but it is a small split (24 chunks) and has no teacher reference.
- **Factual recall is unreliable** (the Don Quixote answer is a hallucination) and English remains ~2.9–3.2× the teacher's perplexity. Expect a much weaker model than the 35B-A3B.
- **Long reasoning is untested.** The 5 short prompts above answered directly, but prompts that ask for step-by-step reasoning open a reasoning block, and 2 of 3 such runs were still open at a 768-token cap (the content was coherent and self-checking, e.g. 17×23 = 391 verified two ways; termination beyond 768 tokens was not tested). Use `enable_thinking=False` / `-rea off` for short direct answers.
- Chat template note: by default the template ends the generation prompt with `<think>` (reasoning effort high); `enable_thinking=False` ends with `<think></think>`.
- Research checkpoint: not safety-tuned beyond what the base model provided, and not evaluated for safety.

## Usage

**Transformers (BF16):**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
repo = "Theunixroot/Qwen4-9B-A3B"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype="bfloat16", trust_remote_code=True, device_map="auto")
msgs = [{"role": "user", "content": "¿Cuántos planetas tiene el sistema solar? Responde en una frase corta."}]
prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
ids = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**ids, max_new_tokens=64, do_sample=False)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

The BF16 weights are ~16.8 GiB; the model is a **9B-A3B MoE (48 experts, top-8)**, so it needs memory for all 9B parameters even though only ~3B are active per token.

**llama.cpp (Q4_K_M, `Qwen4-9B-v3-Q4_K_M.gguf`):** requires a `llama.cpp` build with the `qwen4exp` architecture (tested with ggml-org/llama.cpp commit `fda623a`):

```bash
./llama-cli -m Qwen4-9B-v3-Q4_K_M.gguf -rea off --temp 0 -n 128 -p "Return only a JSON object with keys city and country for Rome."
```

The Q4_K_M file passes the norm gate (154/154 tensors) and gives 10/12 on the battery above.

## Code and full report

Pipeline, training code, per-step logs, all JSON result files and the complete write-up (including the v1 → v2 zero-training history): <https://github.com/TheUnixRoot/AI-infra-study/tree/main/b3_4_qwen4_9b_surgery> (`README.md` §8 for this model). Zero-training baseline and pruning comparisons: tag [`v2-zero-train`](https://huggingface.co/Theunixroot/Qwen4-9B-A3B/tree/v2-zero-train).

## License and attribution

Apache License 2.0. Derived from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) © Qwen Team, Alibaba Cloud; tokenizer files come from the base model. Changes: expert and router slicing, PLE compaction, removal of the vision and MTP components, and the healing fine-tune merged into the weights. Training data are the open datasets listed in the metadata, each under its own license.
