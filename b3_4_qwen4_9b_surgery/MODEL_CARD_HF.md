---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
library_name: transformers
pipeline_tag: text-generation
tags:
  - qwen4
  - moe
  - expert-pruning
  - bf16
  - weight-surgery
---

# Qwen4-9B-BF16

A standalone **9.0B-parameter** text model derived from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) by **zero-training weight surgery**. All credit for the base model goes to the Qwen team. This derivative keeps the Apache 2.0 license of the base model.

## How it was made

- **Experts 256 → 48 per layer.** The kept experts are the top-48 by summed softmax router probability mass over 32,768 calibration tokens (64 × 512). The router `gate.weight` rows are sliced with the same indices.
- **Weights are copied unchanged.** Every tensor stays in the original `BF16` (or `I64` for the 3 n-gram buffers). There was no re-quantization and no training.
- **Dropped:** the vision tower (`model.visual.*`) and `mtp.*`. Architecture is `Qwen4MoeForCausalLM` (`qwen4_moe_text`).
- **PLE n-gram table** is compacted. Empty slots and padding rows are BF16 zeros. `ngram_vocab_size_base=74000`, `split_ngram_parts=1`.
- Size: 5 safetensors shards, 17,999,784,472 bytes, 975 tensors.

## Limitations (please read)

- **The model is not healed, and its expert selection is suboptimal.** The 48 experts per layer were ranked by summed softmax mass over all 256 experts (nearly flat, cv 0.28), not by actual top-8 usage (strongly concentrated, cv 1.37). Cross-validated, this selection keeps only 36.9% of the teacher's top-8 activations, versus about 55% for a top-8 hit-count selection over the same calibration data. An earlier statement that "the router is almost uniform" was an artefact of that criterion and was wrong.
- Measured drift against the teacher: final-layer cosine 0.62. Router split-half stability sensor: WARN.
- A smoke test on a Q4_K_M GGUF (CPU, 7.2 tok/s, 5 prompts) ran without errors or NaN. The outputs were **repetitive and low quality**. No standard benchmark scores were measured, so none are claimed.
- The only quality measurement is a tiny held-out perplexity in PyTorch BF16: **37.9** over 2,040 tokens (EN 182.9 on 2 chunks and ≈128 over 10 chunks, ES 34.0, code 16.0, `<think>` 20.8). It is a rough signal, not a benchmark; per-chunk values range from 8 to 315. Greedy decoding in BF16 is already degraded before any quantization (e.g. it does not complete "The capital of France is" correctly), so the damage comes from the expert cut, not from GGUF conversion.
- Treat it as a research artifact for studying MoE expert pruning. It is not a replacement for the 35B-A3B model. Distillation or fine-tuning is recommended before real use.

## Update: v2 (zero-training, final) — still not coherent

Everything above describes **v1**. A second zero-training checkpoint, **v2**, was built with a corrected expert criterion (REAP-total saliency instead of summed softmax mass), a natural multi-domain calibration corpus and a rebuilt PLE table. It is a local research checkpoint and is **not released**. It is better, but it does not pass the coherence gate, so the limitations above still apply.

| Same fp32 harness, 16 held-out chunks × 256 tokens | Teacher 35B-A3B | v1 | **v2** |
| :-- | --: | --: | --: |
| Perplexity, base 8 chunks | 6.92 | 35.45 (5.1×) | **20.77 (3.0×)** |
| Perplexity, all 16 chunks | 7.45 | 63.12 | **34.15** (−46 % vs v1) |
| EN · ES · code · `<think>` (2 chunks each) | 12.7 · 11.6 · 3.36 · 4.64 | 153.6 · 31.3 · 17.4 · 18.9 | 74.8 · 32.7 · 14.1 · **5.38 (1.16×)** |
| Q4_K_M, 12-prompt greedy battery: correct / loops | — | 4/12 / 6 | **6/12 / 4** |
| Coherence gate (PPL ≤ 2.5× the teacher, ≥ 7/12, ≤ 2 loops) | — | fails | **fails (`COHERENT: false`)** |

- English is the weakest domain (5.9× the teacher on the base chunks, 7.0× on 8 extra chunks); `<think>` is almost recovered.
- With the teacher's **exact** PLE table (a diagnostic, not a checkpoint) v2 reaches PPL 15.73 (2.27×), so the compact PLE costs about 25 %. Replacing each slot's vector by means, shrunk means, sharpened means or gated variants of the ~26 colliding teacher rows, with or without restoring the norm, never beat the shipped top-1 vector (best 20.57 vs 20.77). Closing the gap needs gradient steps, not a better choice of vectors.
- No standard benchmark was run, so none is claimed. Details, tables and reproduction: [`README.md` §7](README.md#7-v2-and-closure-of-the-zero-training-line).

## Update: v3 (healed, passes the coherence gate) — local research checkpoint, not released

After the zero-training line was closed, **v3 = v2 + a healing pass** (Nivel 1): 712 M trainable parameters (PLE table, routers, hyper-connections, norms and rank-16 LoRA on attention, DeltaNet, shared and routed experts, merged into the BF16 weights), 13.1 M tokens of open data (EN 35 % / ES 20 % / code 20 % / `<think>` 20 % / chat 5 %), one H100 for 84 min, about 4.6 EUR. The corpus was de-duplicated against the held-out chunks; the teacher was never used (plain cross-entropy).

| Same fp32 harness | Teacher 35B-A3B | v1 | v2 | **v3** |
| :-- | --: | --: | --: | --: |
| Perplexity, base 8 chunks | 6.92 | 35.45 | 20.77 | **10.30** (1.49×) |
| Perplexity, all 16 chunks | 7.45 | 63.12 | 34.15 | **16.13** |
| EN · ES · code · `<think>` | 12.7 · 11.6 · 3.36 · 4.64 | 153.6 · 31.3 · 17.4 · 18.9 | 74.8 · 32.7 · 14.1 · 5.38 | 37.3 · 18.4 · 7.52 · 2.18 |
| Q4_K_M, 12-prompt greedy battery: correct / loops | — | 4/12 / 6 | 6/12 / 4 | **10/12 / 0** |
| Out-of-distribution PPL (24 chunks: WikiText-2, Wikipedia ES, CPython stdlib) | — | — | 32.97 | **14.58** (0.44×) |
| Coherence gate (PPL ≤ 2.5× teacher, ≥ 7/12, ≤ 2 loops) | — | fails | fails | **passes (`COHERENT: true`)** |

**Reservations & closure.** (1) v3's `<think>` perplexity (2.18) is *below* the teacher's (4.64): that points to adaptation to the OpenR1 distribution and its chat template, not to better reasoning. (2) The 16 gate chunks share source distributions with the training corpus (no copied passages, but the same kinds of text); the out-of-distribution split above is the independent check and agrees. (3) English is still 2.9–3.2× the teacher and factual recall is unreliable (it answered "William Quixote" for the author of Don Quixote). (4) **Standard BF16 evaluation & closure (`bench/`, experiment archived):** on `GPQA Diamond` (`198` questions vs `Qwen4-35B-A3B` official `86.9%`), v3 scored **`29.29% ± 3.24%`** (`58/198`, `acc_norm` 0-shot MC) and **`21.21% ± 2.91%`** (`42/198`, `lm-eval` `flexible-extract` with `enable_thinking=True`, `reasoning_effort="high"`, `32K` cap) / **`26.77%`** (`53/198`) with clean offline format rescue (`41` strict `\boxed{X}` + `12` clean EOS alt-format hits; `17.17%` repetition loops; `163/198` closed `</think>`; only `19/198` overlap with MC). `WikiText-2` = `24.38`, `ARC-Challenge` = `45.05% ± 1.45%`. See [`hf_cards/README_v3.md`](hf_cards/README_v3.md) and [`README.md` §8](README.md#8-v3-healing-nivel-1-done). The experiment is officially closed with no further training or evaluation planned.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
path = "Qwen4-9B-BF16"
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype="bfloat16", trust_remote_code=True)
```

Pipeline, tests and diagnostics: see [`README.md`](README.md) and [`SURGERY_AUDIT.md`](SURGERY_AUDIT.md).

## License and attribution

Apache License 2.0. Derived from `Qwen/Qwen4-35B-A3B` © Qwen Team, Alibaba Cloud. Tokenizer files come from the base model. Changes: expert and router slicing, PLE compaction, and removal of the vision and MTP components.
