---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
library_name: transformers
pipeline_tag: text-generation
tags:
  - qwen4
  - moe
  - pruned
  - zero-training
  - bf16
  - research
---

# Qwen4-9B-A3B · v2 (zero-training structural pruning baseline)

> **Warning: this tag is a research artifact, not a chat model.**
> It is the *uncurated structural seed*: `Qwen/Qwen4-35B-A3B` pruned from 256 to 48 experts per layer with **no training of any kind** (0 gradient steps, 0 EUR). It fails the coherence gate (`COHERENT: false`): perplexity is 3.0× the teacher's, the greedy battery gets 6/12 and 4 answers fall into repetition loops. **Do not use it for direct chat.**
> The curated, coherent model (this seed + a short healing pass) is on **`main`** (tag `v3-healed`): <https://huggingface.co/Theunixroot/Qwen4-9B-A3B>.

This is the exact checkpoint that was fed into the healing pass, kept so the pruning step can be studied and reproduced on its own. All credit for the base model goes to the Qwen team; the Apache 2.0 license of the base model is kept.

It is a **Mixture-of-Experts with 9.0B total parameters and ~3B active per token** (48 routed experts per layer, top-8, 40 layers), architecture `Qwen4MoeForCausalLM` (`qwen4_moe_text`). The vision tower and the `mtp.*` heads were dropped. Five safetensors shards, BF16, 17,999,784,472 bytes.

## How v2 was built

1. **Expert pruning 256 → 48 per layer, router rows sliced with the same indices.** Weights of the kept experts are copied byte for byte (no re-quantization). Top-k routing stays at 8.
2. **Selection criterion C3b = REAP-total** (Σ over routed tokens of router gate × ‖expert output‖₂; the *sum* variant of the REAP saliency, [arXiv 2510.13999](https://arxiv.org/abs/2510.13999)), computed on a 98,304-token multi-domain calibration corpus (EN / ES / code / `<think>` / chat, open datasets). v1 had used the summed softmax probability mass of the router, which is almost flat over 256 experts and picked poorly.
3. **PLE compaction.** The teacher's per-layer-embedding n-gram table (≈ 20.5B parameters) is replaced by a compact table of 1,185,792 × 128 rows with `ngram_vocab_size_base = 74000` (151.7M parameters, ~26 teacher rows share each slot; each slot keeps the vector of its most frequent colliding n-gram, frequencies from a 4.01M-token corpus).

Every tensor is kept in the original BF16 (or `I64` for the three n-gram buffers). Norm gate on the Q4_K_M conversion: 154/154 PASS.

### Why the zero-training line stops here

Experiments 1 and 1b tried to build a better PLE vector per shared slot in closed form (count-weighted mean, shrinkage, sharpened means, gated variants, with and without restoring the vector norm). **None beat the shipped top-1 vector** (best 20.57 vs 20.77 PPL, inside the noise between two top-1 tables built from different corpora: 20.64 vs 20.77). Cosine similarity to the exact vector improved while perplexity got worse, so cosine is the wrong proxy, and perplexity falls monotonically with the vector norm. Conclusion: for a table where ~26 teacher rows share one slot, the top-1 vector is already at the zero-training ceiling; the remaining gap to the exact PLE (about 25 % of PPL) needs gradient steps. That is what the healing pass in `main` does.

## Results (same fp32 layer-by-layer harness, 16 held-out chunks × 256 tokens)

Held-out chunks are de-duplicated against the calibration corpora (8-gram overlap ≤ 0.02). Teacher = `Qwen4-35B-A3B` BF16 with its exact PLE.

| | Teacher 35B-A3B | v1 (softmax mass) | **v2 (this tag)** | third-party `AGofficial/Qwen4-9b-Preview` |
| :-- | --: | --: | --: | --: |
| Selection / PLE source | — | softmax mass, repo-docs corpus | REAP-total (C3b), multi-domain corpus | different expert choice, English-only calibration |
| PPL, base 8 chunks | 6.92 | 35.45 (5.1×) | **20.77 (3.0×)** | not measured |
| PPL, all 16 chunks | 7.45 | 63.12 | **34.15** (−46 % vs v1) | not measured |
| EN · ES · code · `<think>` (2 chunks each) | 12.7 · 11.6 · 3.36 · 4.64 | 153.6 · 31.3 · 17.4 · 18.9 | 74.8 · 32.7 · 14.1 · **5.38 (1.16×)** | not measured |
| Q4_K_M 12-prompt greedy battery: correct / loops | — | 4/12 / 6 | **6/12 / 4** | 7/12 / 5 (IQ1_S) |
| Coherence gate (PPL ≤ 2.5× teacher, ≥ 7/12, ≤ 2 loops) | — | fails | **fails (`COHERENT: false`)** | fails |

`AGofficial/Qwen4-9b-Preview` is a third-party GGUF that, per its own card, is also **zero-training surgery** (done on an already-quantized UD-IQ1_S teacher, tensors copied byte for byte, 0 gradient steps). It is included only as a reference for the same method class on the same `llama.cpp` build and template; its kept experts overlap ours only at chance level (17.9 % of router rows).

PLE ablations (diagnostics, not checkpoints; same harness):

| Variant | Result |
| :-- | :-- |
| **v2 as shipped (compact PLE, top-1 vector per slot)** | PPL base 8 **20.77** (3.0×) |
| v2 with the teacher's **exact** PLE | PPL base 8 **15.73** (2.27×); all 16 chunks 25.53 |
| v1 selection, PLE of `layers.1` **zeroed** (8 base chunks) | 186.8, vs 37.9 with its compact PLE: switching the PLE off makes it ~5× worse |
| v1 selection, exact teacher PLE (4 chunks) | 35.9 vs 51.3 with the compact PLE (−30 %) |

PLE fidelity (v1 table, 4 held-out chunks vs the teacher's exact rows): only 12–30 % of the lookups return the identical teacher vector and 70–88 % return another n-gram's vector, yet the compact table is still strongly helpful.

- English is the weakest domain (5.9× the teacher on the base chunks, 7.0× on 8 extra chunks); `<think>` is almost recovered.
- The compact PLE costs about 25 % of perplexity (20.77 → 15.73 with the exact table); even the exact-PLE ceiling (2.27×) is the only variant that stays under the 2.5× gate.
- Selection by teacher top-8 retention did **not** predict perplexity: C1 (top-8 hit count) keeps the most activations (35.1 % on the held-out) but loses to C3b (31.7 %) once the network is executed (27.16 vs 20.77 PPL base 8).
- No standard benchmark was run, so none is claimed.

## Files

`model-0000{1..5}-of-00005.safetensors` + `model.safetensors.index.json`, `config.json`, `generation_config.json`, tokenizer files (`tokenization_qwen4.py`, `tiktoken.model`, `tokenizer_config.json`, `encoding_qwen4.py`, `tokenizer-compat/`) and `v2_provenance.json`. Load with `transformers` and `trust_remote_code=True`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
rev = "v2-zero-train"
tok = AutoTokenizer.from_pretrained("Theunixroot/Qwen4-9B-A3B", revision=rev, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("Theunixroot/Qwen4-9B-A3B", revision=rev, torch_dtype="bfloat16", trust_remote_code=True)
```

## Code and full report

Pipeline, scripts, per-experiment JSON data and the full write-up (v1 → v2 → Experiments 1/1b → healing): <https://github.com/TheUnixRoot/AI-infra-study/tree/main/b3_4_qwen4_9b_surgery> (see `README.md` §7 for this checkpoint).

## License and attribution

Apache License 2.0. Derived from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) © Qwen Team, Alibaba Cloud. Tokenizer files come from the base model. Changes: expert and router slicing, PLE compaction, and removal of the vision and MTP components.
