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
  - wikimedia/wikipedia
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

> [!WARNING]
> **Status: Closed / Archived Research Experiment** — This checkpoint is an experimental research artifact studying the limits of aggressive MoE expert pruning (`256 → 48` experts/layer) followed by lightweight healing. It is **not recommended for production use, factual QA, or scientific reasoning**. Although Level-1 healing recovers general text fluency and compression, on graduate-level scientific reasoning (`GPQA Diamond`) it performs near the 4-choice random baseline (~`27–29%` vs `86.9%` for `Qwen/Qwen4-35B-A3B`) and enters repetition loops on `17.17%` of long out-of-distribution CoT traces.

> [!NOTE]
> **2026-12-16 · Format update (weights unchanged).** The checkpoint now uses the official Qwen4 layout (`Qwen4MoeForConditionalGeneration`, `language_model_only: true`, tensors under `model.language_model.*`) so it can be served with vLLM. All tensors are bit-identical to the previous revision, which stays available as tag [`v3-causallm-format`](https://huggingface.co/Theunixroot/Qwen4-9B-A3B/tree/v3-causallm-format). See [`MODIFICATIONS_v3.md`](MODIFICATIONS_v3.md).

<!-- showcase:start -->
> **Part of the [Edge & MoE Compression Lab collection](https://huggingface.co/collections/Theunixroot/edge-and-moe-compression-lab-gtx-1050-and-low-budget-h100-6b17ede5715c776528152679)** · Code, scripts, raw measurements and the negative results: [`TheUnixRoot/AI-infra-study`](https://github.com/TheUnixRoot/AI-infra-study) on GitHub

**Same fp32 layer-by-layer harness for every column; 16 held-out chunks x 256 tokens (8 base + 8 extra EN). `Q4_K_M` battery: 12 greedy prompts.**

| | Teacher `Qwen4-35B-A3B` | v2 (pruned, zero-training) | **v3 healed (this repo)** |
| :-- | --: | --: | --: |
| Experts per layer | 256 | 48 | 48 |
| PPL, base 8 chunks | 6.92 | 20.77 (3.0x) | **10.30 (1.49x)** |
| PPL, all 16 chunks | 7.45 | 34.15 | **16.13 (2.17x)** |
| `Q4_K_M` battery: correct / loops | n/a | 6/12 / 4 | **10/12 / 0** |
| GPQA Diamond (BF16: MC / CoT clean rescue) | **86.9%** | n/a | **29.29%** / **26.77%** (`21.21%` raw `lm-eval`) |
| Size | n/a | n/a | BF16 16.8 GiB · `Q4_K_M` 5.2 GiB |
| Training cost | n/a | 0 | ≈ 4.6 EUR (1x H100, 84 min, 13.1 M tokens) |

Standard BF16 evaluations confirm the capability ceiling: `GPQA Diamond` 0-shot MC `29.29% ± 3.24%` (`acc_norm`), `GPQA Diamond` 0-shot CoT with `enable_thinking=True` / `reasoning_effort="high"` (`32K` token cap, L40S `vLLM`): `21.21% ± 2.91%` raw `lm-eval` `flexible-extract` / `26.77%` (`53/198`) with clean offline format rescue vs `Qwen4-35B-A3B` official `86.9%`; `WikiText-2` PPL `24.38`, `ARC-Challenge` 25-shot `45.05% ± 1.45%`. Needs a `llama.cpp` build with the `qwen4exp` architecture (tested with ggml-org/llama.cpp `fda623a`).

```bash
./llama-cli -m Qwen4-9B-v3-Q4_K_M.gguf -rea off --temp 0 -n 128 -p "Return only a JSON object with keys city and country for Rome."
```
<!-- showcase:end -->


A compact **Mixture-of-Experts with 9.0B total parameters and ~3B active per token** (48 routed experts per layer, top-8 routing, 40 layers), derived from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) by structural expert pruning followed by a short healing fine-tune. All credit for the base model goes to the Qwen team; the Apache 2.0 license of the base model is kept.

Text-only (vision tower and MTP heads removed; the config keeps the official multimodal class with `language_model_only: true`). Files: BF16 safetensors (5 shards, 16.8 GiB) and a `Q4_K_M` GGUF (5.2 GiB, `llama.cpp` architecture `qwen4exp`).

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

### GPQA Diamond Evaluation & Forensic Analysis

Evaluated in native `bfloat16` (`lm-eval==0.4.13`) across all `198` GPQA Diamond questions using both direct multiple-choice loglikelihood (2 GB `GTX 1050` with layer-by-layer streaming `--backend layer_stream`, 0 EUR) and full generative Thinking Mode on `NVIDIA L40S 48 GB` (`vLLM 0.35.0`, `1815.96 s`, `enable_thinking=True`, `reasoning_effort="high"`, `preserve_thinking=True`, `think_end_token="</think>"`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `max_gen_toks=32768`, `max_model_len=40960`):

| Benchmark / Scoring Mode (`198` questions) | Setup / Condition | `Qwen4-9B-A3B` (BF16) | `Qwen4-35B-A3B` (Official) | 4-Choice Random |
| :--- | :--- | ---: | ---: | ---: |
| `gpqa_diamond_zeroshot` (`acc_norm`) | 0-shot MC loglikelihood, `GTX 1050` `layer_stream` (`1.19 GiB` peak VRAM) | **29.29% ± 3.24%** (`58/198`) | 86.9% | 25.00% |
| `gpqa_diamond_cot_zeroshot` (`strict-match`) | Generative CoT (`think=high`, `32K`), `L40S` `vLLM` *(template mismatch)* | **0.00%** (`0/198`) | **86.9%** | 25.00% |
| `gpqa_diamond_cot_zeroshot` (`flexible-extract`) | Same run, `lm-eval` default `(\([A-Z]\))` regex | **21.21% ± 2.91%** (`42/198`) | **86.9%** | 25.00% |
| `gpqa_diamond_cot_zeroshot` *(clean offline rescue)* | `\boxed{X}` + clean alternative EOS formats *(3 false positives excluded)* | **26.77%** (`53/198`) | **86.9%** | 25.00% |
| `gpqa_diamond_cot_zeroshot` *(upper bound incl. truncated)* | Same, including `2` tentative matches in length-truncated traces | **27.78%** (`55/198`) | **86.9%** | 25.00% |

Additional `L40S` `vLLM` Phase-1 tasks completed cleanly in BF16: `wikitext` (62/62, `97.84 s`) = **`24.38` word perplexity**, `arc_challenge` 25-shot (1,172/1,172, `430.06 s`) = **`45.05% ± 1.45%` `acc_norm`** (`40.36%` `acc`).

**Forensic audit across all `198` generative CoT outputs:**

- **Mutually exclusive breakdown (`198`):**
  - `41` (`20.71%`) correct with strict `\boxed{X}`.
  - `106` (`53.54%`) wrong letter with well-formed `\boxed{X}` (fluent derivations built on hallucinated premises or equations).
  - `12` (`6.06%`) truncated at the `32K`-token ceiling (`12/12` failed to close `</think>` and `100%` were stuck in repetition loops or unresolved reasoning doubt).
  - `39` (`19.70%`) terminated via EOS before `32K` without `\boxed{X}` (`21` closed `</think>`, `18` ended without `</think>`): `37/39` emitted another explicit option format (`The answer is X`, `(X)`, `option X`, `**X**`), recovering **`12` genuine extra hits** (`25` wrong, `2` unextracted prose/loop), bringing clean EOS rescued accuracy from `41/198` to **`53/198` (`26.77%`)**.
- **Generation stability & option distribution:** `163/198` (`82.32%`) closed `</think>` cleanly, while **`34/198` (`17.17%`)** entered repetition loops (`27` 8-gram repeats, `6` char-repeat tails, `1` line repeat; `0` loops among the `41` `\boxed{X}` hits vs `12/12` in `32K` cutoffs). Predictions showed no single-letter collapse (`D: 51, C: 45, A: 44, B: 44, unextracted: 14` vs ground truth `B: 60, A: 55, C: 46, D: 37`).
- **Question-level MC vs. CoT overlap:** Comparing direct `acc_norm` (`58/198`) against clean rescued CoT (`53/198`), only **`19/198`** questions were solved by both, vs **`15.5`** expected under statistical independence (`39` MC-only, `34` CoT-only, `106` neither). Enabling long `32K` reasoning does not outperform unreasoned multiple-choice loglikelihood on this pruned checkpoint.

## Key Takeaway & Project Status

- **General-text perplexity does not measure reasoning retention:** In `llama.cpp` (`ctx=512`), `Qwen4-9B-A3B v3` (`Q4_K_M`, `5.23 GiB`) scores **`0.947 bpb`** on WikiText-2 and **`0.946 bpb`** on a multilingual mix (better compression than official Gemma 4 E4B Q4_0 at `1.089` / `1.051 bpb`), yet lands at **`26.77–29.29%`** on GPQA Diamond against `Qwen4-35B-A3B`'s **`86.9%`**.
- **Mechanical cause:** Structural pruning removed `81.25%` of routed experts (`256 → 48`, retaining only ~`38%` of the teacher's *top-8* activations) and compacted `99.3%` of the PLE n-gram table, stripping long-tail scientific and factual knowledge; Level-1 Cross-Entropy healing (`~13.1M` tokens, `~4.6 EUR`) restores syntax and `<think>` formatting, but cannot rebuild pruned expert capacity.
- **Experiment closed:** There will be **no further evaluation or retraining rounds** on this checkpoint. The repo remains archived as an open empirical reference of what recovers and what breaks when aggressively pruning `Qwen4-35B-A3B` down to `9B-A3B`.

## Limitations and methodological reservations

- **`<think>` perplexity (2.18) is below the teacher's (4.64).** A pruned model should not beat the 35B at modelling the same text. The likely cause is adaptation to the OpenR1 distribution and its chat template (20 % of the training mix; the template header and reasoning boilerplate are identical in the training documents and in the held-out `<think>` chunks). It is not evidence of better reasoning, and the gate's base-8 limit is met largely thanks to `<think>` and code.
- **The 16 gate chunks come from the same kinds of source as the training corpus** (no copied passages, but the same distributions). The out-of-distribution table above is the independent check and agrees in direction and size (0.44× v2's PPL, vs 0.50× on base 8), but it is a small split (24 chunks) and has no teacher reference.
- **Factual recall and graduate reasoning are weak** (the Don Quixote prompt hallucinates "William Quixote", English held-out PPL remains ~2.9–3.2× the teacher, and GPQA Diamond stays near 4-choice random chance at ~27–29% even with 32K CoT enabled).
- **Long reasoning behavior at `32K`:** Short prompts often answer directly, while formal reasoning tasks close `</think>` in `82.32%` of GPQA Diamond prompts, enter repetition loops in `17.17%` of cases, and frequently format answers as `\boxed{X}` rather than `(X)`. Use `enable_thinking=False` / `-rea off` for short direct tasks.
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

**vLLM (BF16 weights, FP8 online quantization):** tested with the `vllm/vllm-openai:qwen4` image on an NVIDIA L40S:

```bash
vllm serve Theunixroot/Qwen4-9B-A3B --trust-remote-code --quantization fp8 --max-model-len 8192
```

Measured there: loads in ~4 min (cold), 27.3 GiB of KV cache free. LoRA adapters on attention and experts are applied; LoRA on the router (`mlp.gate`) is ignored. SGLang's `qwen4` image does not run this model on Ada (sm_89) GPUs (see `MODIFICATIONS.md`).

**llama.cpp (Q4_K_M, `Qwen4-9B-v3-Q4_K_M.gguf`):** requires a `llama.cpp` build with the `qwen4exp` architecture (tested with ggml-org/llama.cpp commit `fda623a`):

```bash
./llama-cli -m Qwen4-9B-v3-Q4_K_M.gguf -rea off --temp 0 -n 128 -p "Return only a JSON object with keys city and country for Rome."
```

The Q4_K_M file passes the norm gate (154/154 tensors) and gives 10/12 on the battery above.

## Code and full report

Pipeline, training code, per-step logs, benchmark harness (`b3_4_qwen4_9b_surgery/bench/`) and the complete write-up (including the v1 → v2 zero-training history): <https://github.com/TheUnixRoot/AI-infra-study/tree/main/b3_4_qwen4_9b_surgery> (`README.md` §8 for this model). Zero-training baseline and pruning comparisons: tag [`v2-zero-train`](https://huggingface.co/Theunixroot/Qwen4-9B-A3B/tree/v2-zero-train).

## Data Provenance & Licensing Note

The repository license is **Apache-2.0** for the model weights as released by this author. The v3 healing fine-tune (13.1 M tokens)
used the open datasets listed in the metadata, each under its own license. Two of them are **not permissive** and are disclosed here
explicitly:

| Dataset used in v3 healing | Share of the healing mix | License | Notes |
| :-- | --: | :-- | :-- |
| [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.es`, technical-topic search subset, `eswiki_tech`) | ~0.1 M tokens (~0.4 %) | **CC BY-SA 3.0 and GFDL** (as declared on the dataset card) | Text © Wikipedia contributors, used under CC BY-SA. Attribution: *Wikipedia, The Free Encyclopedia* (Spanish edition), <https://es.wikipedia.org>. |
| [`codeparrot/codeparrot-clean`](https://huggingface.co/datasets/codeparrot/codeparrot-clean) | ~2.4 M tokens (~10 %) | **Not declared** on the dataset card | Python files scraped from public GitHub repositories under **mixed licenses** (including copyleft ones such as GPL). |

Both sources are kept in the list above for transparency. **v3 is a research artifact.** Anyone planning commercial use should review
the licenses of these healing datasets and decide whether they are acceptable for their use case; this note is not legal advice.

The next checkpoints from this project (the `b3_5` ladder in AI-infra-study) are trained only on an **audited permissive corpus**
(CC0, ODC-By, CC-BY-4.0, Apache-2.0, MIT and the author's own data; no CC-BY-SA, NC or undeclared-license data), with the manifest and
license checks published alongside the code.

## License and attribution

Apache License 2.0. Derived from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) © Qwen Team, Alibaba Cloud; tokenizer files come from the base model. Changes: expert and router slicing, PLE compaction, removal of the vision and MTP components, and the healing fine-tune merged into the weights. Training data are the open datasets listed in the metadata, each under its own license; see the *Data Provenance & Licensing Note* above for the CC BY-SA (Wikipedia) and undeclared-license (codeparrot-clean) sources used in the v3 healing mix.
