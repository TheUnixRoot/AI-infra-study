# B3.4 · Qwen4-9B-BF16: zero-training weight surgery on `Qwen/Qwen4-35B-A3B`

Reproducible pipeline that turns the 35B-A3B MoE checkpoint into a standalone **9.0B-parameter BF16 text model**. It uses no gradient steps, no re-quantization, and no full 114 GB download. The model is built by streaming tensors over HTTP Range requests and slicing them.

> **Honest status (2026-12-07):** the surgery is bit-exact and every checkpoint loads and generates in llama.cpp. The **zero-training line is closed and negative** (v1 and v2 are not coherent: v2 is 3.0× the teacher, `COHERENT: false`, [§7](#7-v2-and-closure-of-the-zero-training-line)). A **healing pass (Nivel 1: 712 M trainable parameters, 13.1 M tokens, one H100, ≈ 4.6 EUR)** then produced **v3**, which passes the pre-registered coherence gate (`COHERENT: true`): held-out PPL base8 **10.30 = 1.49× the teacher**, Q4_K_M **10/12** on the battery with **0 loops**, and the improvement also holds on text from outside the training sources ([§8](#8-v3-healing-nivel-1-done)). Two methodological reservations apply and are stated in §8.6: the `<think>` PPL (2.18) is *below* the 35B teacher's (4.64), which points to adaptation to OpenR1 and its chat template, and the 16 gate chunks share source distributions with the training corpus. v3 started as a local research checkpoint and was later published on Hugging Face (see §8.8).

## 1. What the surgery does

| Step | Source (`Qwen4-35B-A3B`) | Target (`Qwen4-9B-BF16`) |
| :-- | :-- | :-- |
| Routed experts | 256 per layer | **48** per layer (top-48 by router mass) |
| Router `gate.weight` | `[256, 2048]` | `[48, 2048]`, rows 1:1 with the kept experts |
| Layers | 40 (`full_attention_interval=4`) | 40, unchanged |
| PLE n-gram table | 128 shards, 40.96 GB | compact table with empty slots and padding rows set to BF16 zeros |
| `model.visual.*`, `mtp.*` | 0.89 GB + 1.72 GB | **dropped**, never downloaded |
| Architecture | `Qwen4MoeForConditionalGeneration` | `Qwen4MoeForCausalLM` (`qwen4_moe_text`) |

Measured source facts (from `contract_audit.json`): the safetensors total is 113,646,722,552 B. The routed experts take 64.4 GB and the PLE n-gram table takes 40.96 GB. The trunk dtypes are 1099 `BF16` plus 3 `I64`.

Measured output: 5 shards, `total_size = 17,999,784,472` B, 975 tensors in the index.

$$
N_{\text{params}}=\frac{17{,}999{,}784{,}472\ \text{B}}{2\ \text{B/param}}\approx 9.00\times10^{9}
$$

Cross-check with the closed-form expert block (checked by `tests/test_qwen4_bf16_surgery.py`). Each expert has `gate/up/down` projections with `moe_intermediate_size=512` and `hidden=2048`, so one expert holds $3\cdot 2048\cdot 512 = 3.15\text{M}$ parameters. Keeping 48 of 256 experts removes $\tfrac{208}{256}=81.25\%$ of the routed-expert mass.

## 2. Zero double quantization

- Every layer tensor is copied byte-for-byte (`BF16` stays `BF16`), except two deliberate changes: the routed experts and router are sliced 256→48, and the PLE n-gram table is compacted (its 3 `I64` buffers are **regenerated** for `ngram_vocab_size_base=74000`, not copied).
- Expert slicing is index selection on the expert axis. The router rows use the same indices.
- Compute dtype for the router calibration was benchmarked on `layers.0` (`bf16` vs `fp32`). `fp32` won on CPU for all 40 layers. It only affects calibration math, never the exported weights.
- `.ple.norm_*` and `.indexer.*_layernorm` are kept raw, with no `+1`.
- The `I64` audit used a 280-byte Range read. The multipliers, primes and offsets all match, and `ngram_heads_*` were regenerated for `ngram_vocab_size_base=74000` with `split_ngram_parts=1`.
- Exact key, shape and dtype diff against `Qwen4MoeForCausalLM` on `meta`: `hf_ref_equal = true`.

## 3. Router selection

Calibration is `router_calib.txt`, 64 chunks × 512 tokens = 32,768 tokens. Experts are ranked by summed softmax probability mass:

$$
m_e=\sum_{t=1}^{T}p_t(e),\qquad \text{retained}_\ell=\frac{\sum_{e\in \text{top-48}}m_e}{\sum_{e=1}^{256}m_e}
$$

![Router sparsity across 40 layers](../artifacts/qwen4_router_sparsity.png)

Plot and data: [`artifacts/qwen4_router_sparsity.png`](../artifacts/qwen4_router_sparsity.png) and [`artifacts/router_selection_48.json`](../artifacts/router_selection_48.json).

| Metric (40 layers) | Value |
| :-- | :-- |
| Mean mass retained by top-48 | **25.68%** (min 22.73%, max 29.90%) |
| Uniform baseline $48/256$ | 18.75% |
| Normalized entropy of the softmax mass (layer 0) | 0.991 (flat because it includes all 256 probabilities; top-8 usage is **not** flat, see below) |
| Top-8 activations retained (in-sample / cross-validated) | 38.2% / 36.9% |

**Correction (post-hoc analysis).** An earlier version of this section said the router is "almost uniform" and that there was "no sharp expert concentration to exploit". That was an artefact of the selection criterion, not a property of the model. The ranking above uses the summed softmax probability over **all 256** experts per token (coefficient of variation across experts only **0.28**), which is dominated by the diffuse tail. What matters is which experts are actually activated in the top-8: that usage is strongly concentrated (**cv 1.37**, 1.25 experts per layer with zero hits in 32K tokens).

Cross-validated on the v1 statistics (select on half A, evaluate on half B; mean of 40 layers):

| Selection rule (48 of 256) | Teacher top-8 activations retained | Set overlap with the v1 choice |
| :-- | --: | --: |
| Summed softmax mass (this checkpoint) | 36.9% | 100% |
| Top-8 hit count | **54.9%** | 40.4% |
| Oracle (select on the evaluation half) | 60.1% | — |

So this checkpoint discards roughly 63% of the activations the teacher actually uses, and a hit-count selection over the same 32,768 calibration tokens would have kept about 55%. The sampling noise of the 32K-token calibration is a minor factor (split-half reliability r = 0.946); the criterion and the calibration mix are the main causes of the quality gap. The v2 checkpoint (`--tag v2`) with a corrected criterion and a natural multi-domain calibration corpus is described in [§7](#7-v2-and-closure-of-the-zero-training-line).

## 4. PLE hashing

The 64-bit n-gram hash uses `splitmix64` with per-layer multipliers. It is deterministic and matches the C++ implementation. Collisions are resolved by corpus frequency. The compact table has 1,181,583 non-zero rows, and the padding rows `1185514..1185791` are all zero. 99.996% of the calibration rows are non-zero, and the teacher mini-map covers 100% of `router_calib`.

## Diagnostic semaphores

Source: [`SURGERY_AUDIT.md`](SURGERY_AUDIT.md) and [`surgery_diagnostics.json`](surgery_diagnostics.json).

| Sensor | State | Key finding |
| :-- | :-: | :-- |
| S1 · norm integrity (`+1`) | PASS | delta = 1.0 for the audited norms, std delta 0, 0 NaN/Inf |
| S2 · PLE hash bit parity (`splitmix64` vs C++) | PASS | 16,000/16,000 uint64 OK, 1,803 bit-identical copies, 513 mini-map rows OK |
| S3 · router split-half stability | **WARN** | A/B overlap 81.4% on average, mean retention 25.7%, 40/40 layers below 45% retention |
| S4 · teacher (256) vs pruned (48) drift | PASS | final cosine (L39) 0.6238, worst drop Δcos 0.0733 at L17, top-8 overlap L25..39 54.3% |
| S5 · special tokens, domain, PLE hit-rate | PASS | special tokens intact; PLE slots **non-empty** 99.8–99.9% on en/es/code/think. This is occupancy, **not fidelity**: only 12–30% of the lookups return the teacher's exact vector (see §5b) |

S3 stays **WARN**. The semaphore is reported as-is. A final cosine of 0.62 shows that the pruned model has drifted a lot from the teacher.

## 5. Smoke test (Q4_K_M GGUF, CPU)

`scripts/smoke_test_9b.py` ran 5 prompts (en, es, math/think, python, CUDA) with `-ngl 99 -ot "\.ffn_.*_exps\.=CPU" -c 4096 --jinja`. The llama.cpp build had no GPU backend, so everything ran on CPU. There was no KLD or PPL evaluation.

| Metric | Value |
| :-- | :-- |
| GGUF size | 5,618,085,856 B (5.232 GiB) |
| Generation speed | 7.2–7.3 tok/s |
| Prompt speed | 13.7–15.0 tok/s |
| Peak RAM | 8.54–8.56 GiB |
| Return codes / NaN / empty output | 0 / none / none (`all_passed = true`) |

`all_passed` is a mechanical check: the process ran and produced non-empty, finite output. The sampled outputs are **repetitive and low quality**. They loop on the prompt text, as expected for an unhealed 256→48 cut. Fine-tuning or distillation would be the next step.

## 5b. Where the degradation comes from (PyTorch BF16, no GGUF)

To separate surgery damage from GGUF conversion / `Q4_K_M` damage, the BF16 checkpoint was run **layer by layer in PyTorch** (`scripts/eval_9b_local.py`; harness validated against the official HF forward on a tiny model, cosine 0.999999 including right-padded batches). Held-out: 8 chunks × 256 tokens (2 per domain), de-duplicated by 8-gram overlap against both calibration corpora (`scripts/build_eval_heldout.py`). All first-party repo docs/code are already inside the calibration corpora, so the held-out uses WikiText-2 *test* (EN), Spanish Wikipedia technical articles (ES), third-party llama.cpp Python conversion scripts (code) and real `<think>` traces of `open-r1/OpenR1-Math-220k`.

| Metric | Value |
| :-- | :-- |
| Global PPL (2,040 predicted tokens) | **37.9** (uniform over the vocabulary: 248,320) |
| Top-1 next-token accuracy | 38.4% |
| PPL by domain (base held-out, 2 chunks each) | EN 182.9 · ES 34.0 · code 16.0 · `<think>` 20.8 |
| EN with 8 extra de-duplicated chunks | 117.5 (per-chunk 16–315); **10-chunk EN ≈ 128** — the 183 above was inflated by sampling noise |
| Teacher top-8 routing hits that land in the kept 48 experts | mean **38.2%** (min 13.6%, max 58.5% across layers) |

**PLE fidelity (measured against the teacher's exact rows).** For 4 held-out chunks, every (token, head) lookup of the 9B compact table was compared with the real 35B vector (fetched by HTTP Range, 14,071 unique rows). The compact table is 135× smaller (1.19 M vs 160 M rows), so most slots hold another n-gram's vector:

| Chunk (domain) | Identical to the 35B vector | Empty slot | Different n-gram's vector |
| :-- | --: | --: | --: |
| 0 (EN) | 12.0% | 0.1% | 87.9% |
| 2 (ES) | 22.8% | 0.0% | 77.1% |
| 4 (code) | 28.5% | 0.1% | 71.3% |
| 6 (`<think>`) | 29.5% | 0.1% | 70.3% |

**PLE ablations** (same fp32 layer-by-layer harness, `scripts/ablate_ple_9b.py`):

| Variant | Held-out PPL (global · EN · ES · code · `<think>`) |
| :-- | :-- |
| Compact PLE as shipped (8 base chunks) | 37.9 · 182.9 · 34.0 · 16.0 · 20.8 |
| PLE injection of `layers.1` **zeroed** (same 8 chunks) | 186.8 · 837.9 · 170.5 · 115.2 · 74.0 |
| Compact PLE, chunks 0/2/4/6 only | 51.3 (EN 295.4 · ES 15.9 · code 27.3 · `<think>` 54.2) |
| **Exact teacher PLE** on chunks 0/2/4/6 | **35.9** (EN 169.9 · ES 14.8 · code 17.6 · `<think>` 37.4) |

Even with 70–88% of lookups returning another n-gram's vector, the compact PLE is strongly **helpful** (switching it off makes PPL ~5× worse). Restoring the exact teacher PLE would cut PPL by about 30% on those chunks (51.3 → 35.9), so PLE fidelity is a real but secondary part of the damage; the remainder comes from the expert cut. For comparison, the preview's own PLE table (English-only WikiText-2 frequencies) reproduces the teacher vector (cosine > 0.95) for 33% of EN lookups but only 3.8% (ES), 1.1% (code) and 19% (`<think>`).

Bigram heads match more often (18–42%) than trigram heads (6–21%). This is a real part of the damage, but in the 7 layers already run in lockstep against the 35B the layer-wise cosine falls steadily (0.953, 0.926, 0.904, 0.880, 0.835, 0.819, 0.808 for L0..L6), with no extra jump at layer 1 where PLE is injected, so expert pruning dominates early drift. Treat this as a partial result (7/40 layers).

Greedy decode (16 tokens, no chat template): `The capital of France is` → ` the capital of the French.\nThe capital of the French is the capital of`; `1, 2, 3, 4,` → ` 5, 6, 7, 8, 9, `. This is the same degraded behaviour seen in the `Q4_K_M` GGUF, so the damage is already in the BF16 checkpoint and not introduced by conversion or quantization. These are small samples (2,040 tokens, 4 decode sequences): a signal, not a benchmark. EN PPL in particular is very noisy (2 chunks of raw WikiText).

Runtime check and comparable reference: a third-party preview GGUF (`AGofficial/Qwen4-9b-Preview`) answers coherently on the same `llama.cpp` build and chat template (e.g. "The capital of France is Paris." with reasoning off). Its model card states it is **zero-training surgery on an already-quantized teacher** (UD-IQ1_S, tensors copied byte-for-byte, 0 gradient steps), i.e. the same method class as this checkpoint, with a different expert selection and PLE frequency source (English-only calibration). That confirms the runtime and template are healthy and makes it a fair reference for calibration quality: despite a far harsher 1.56 bpw quantization it is clearly more coherent than our BF16. Its norms, SSM and HC tensors are bit-identical to ours (257 F32 tensors), which rules out `+1` / norm-convention bugs, and its kept experts overlap ours only at chance level (17.9% of router rows, none modified), so the difference lies in which experts / PLE rows were chosen.

## 6. Reproduce

```text
scripts/stream_surgery_bf16.py   # --resume --max-layers 8   (experts 256->48, router rows)
scripts/extract_ple_bf16.py      # --resume --max-shards 32  (PLE compact table, mini-map)
scripts/surgery_sensors.py       # S1..S5 -> SURGERY_AUDIT.md
scripts/plot_router_sparsity.py  # artifacts/qwen4_router_sparsity.png
python -m unittest discover -s tests -v
```

Offline unit tests: [`tests/test_qwen4_bf16_surgery.py`](../tests/test_qwen4_bf16_surgery.py). They cover header parsing and Range slicing, BF16 expert slicing with router alignment, PLE hash determinism and collisions, and the parameter count against `config.json`.

Before the GGUF conversion, free space on `D:` is checked: `>= 15.5 GiB` → `Q4_K_M`, `13.5..15.5 GiB` → `Q3_K_M`, `< 13.5 GiB` → stop with `DISK_MARGIN_PAUSE`.

## 7. v2 and closure of the zero-training line

All numbers below are measured with the same fp32 layer-by-layer harness as §5b (`scripts/eval_9b_local.py`): 16 held-out chunks × 256 tokens (8 base = 2 per domain, plus 8 extra EN), de-duplicated by 8-gram overlap against the calibration corpora. Teacher = `Qwen4-35B-A3B` BF16 with the exact PLE, streamed from a local mirror (`artifacts/teacher_eval_v2.json`). Total compute spend of the whole v2 chain: **0 EUR** (no Sonnet call, no cloud GPU).

### 7.1 What v2 changed

- **Calibration corpus v2** (`scripts/build_calib_v2.py`): a natural multi-domain mix instead of the repo's own docs. Router corpus 192 × 512 = 98,304 tokens (EN 41,472 · code 24,576 · ES 19,456 · `<think>` 7,680 · chat 5,120); PLE-frequency corpus 4.01 M tokens. Sources: FineWeb-Edu, FineMath, Tulu-3, `codeparrot-clean` (permissive licences only), CodeFeedback, FineWeb-2 (ES), OpenR1-Math (`<think>`), UltraChat. 8-gram overlap with the held-out ≤ 0.02.
- **Selection criterion.** Seven criteria were scored offline (`scripts/e1_select_v2.py`); four of them (C0, C1, C3b, C4b) plus the v1 selection as a control were then run through the real network (`scripts/e2_eval_v2.py`). Teacher top-8 retention did **not** predict PPL: C1 (top-8 hit count) retains the most activations (35.1 % on the held-out) but loses to C3b (REAP-total, 31.7 %) once the model is actually executed.

  | Criterion (48 of 256 per layer) | Top-8 retained, held-out all16 | PPL base8, compact PLE | PPL base8, exact PLE |
  | :-- | --: | --: | --: |
  | v1 (softmax mass, old corpus) | 36.9 % *(v1 stats)* | 35.45 | 27.67 |
  | C0 · softmax mass, corpus v2 | 25.5 % | 47.11 | 38.46 |
  | C1 · top-8 hit count | 35.1 % | 27.16 | 20.92 |
  | **C3b · REAP-total (Σ g·‖f‖₂)** | 31.7 % | **20.77** | **15.73** |
  | C4b · max-min domain greedy | 28.7 % | 43.06 | 35.19 |

  REAP is the saliency of Cerebras ([arXiv 2510.13999](https://arxiv.org/abs/2510.13999)); the "total" variant sums, instead of averages, over the routed tokens. Data: `artifacts/e1_v2.json`, `artifacts/e2_v2.json`, `artifacts/decision_v2.json`.
- **PLE table rebuilt** from the 4.01 M-token frequency corpus (collisions resolved by frequency, as in v1): 1,185,792 × 128 BF16, 99.98 % of the rows non-zero.

### 7.2 Final numbers

| | PPL base8 | × teacher | PPL all16 | EN (2) | ES (2) | code (2) | `<think>` (2) | Top-1 next-token |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| Teacher 35B-A3B | 6.92 | 1.0× | 7.45 | 12.7 | 11.6 | 3.36 | 4.64 | — |
| v1 BF16 (same harness) | 35.45 | 5.1× | 63.12 | 153.6 | 31.3 | 17.4 | 18.9 | 39.0 % |
| **v2 BF16** | **20.77** | **3.0×** | **34.15** | 74.8 | 32.7 | 14.1 | **5.38 (1.16×)** | 48.4 % |
| v2 BF16 with the teacher's exact PLE (diagnostic, not a checkpoint) | 15.73 | 2.27× | 25.53 | 54.5 | 26.8 | 8.33 | 5.04 | 51.8 % |

- v2 vs v1: all16 PPL **−46 %** (63.12 → 34.15, ratio 0.541); `<think>` is almost recovered (1.16× the teacher). **EN is the weakest domain**: 5.9× on the 2 base chunks and 7.0× on the 8 extra ones (56.2 vs 8.0).
- The compact PLE (135× smaller than the teacher's, ~26 colliding teacher rows per slot) costs about **25 %** of PPL: 20.77 → 15.73 with the exact table. Even so, the exact-PLE ceiling (2.27×) is the only variant under the 2.5× gate.
- **Q4_K_M** (`out/gguf/Qwen4-9B-v2-Q4_K_M.gguf`, 5.232 GiB, norm gate 154/154 PASS, conversion + quantization 1,622 s) on the 12-prompt battery (greedy, `-rea off --temp 0`, regex correctness + 4-gram loop detector):

  | Model | Correct | Loops |
  | :-- | --: | --: |
  | v1 Q4_K_M | 4/12 | 6 |
  | **v2 Q4_K_M** | **6/12** | **4** |
  | third-party preview (IQ1_S) | 7/12 | 5 |
  | **gate** | **≥ 7/12** | **≤ 2** |

- **Verdict (`artifacts/final_verdict_v2.json`): `COHERENT: false`.** PPL gate (≤ 2.5× → base8 ≤ 17.30): 20.77 ✗ · battery ≥ 7/12: 6 ✗ · loops ≤ 2: 4 ✗. Spend: 0 EUR.

### 7.3 Experiment 1 and 1b: the PLE slot vector (why the zero-training line is closed)

Hypothesis: the compact table keeps, for each slot, the vector of its most frequent teacher row (top-1). Replacing it with a better closed-form vector built from *all* ~26 colliding teacher rows should close part of the 20.77 → 15.73 gap. One streaming sweep of the 128 teacher PLE shards (41 GB, ~2 h, network-bound) accumulated per slot `S1 = Σ cᵢvᵢ`, `S2 = Σ cᵢ²vᵢ`, `Σ cᵢ`, `Σ cᵢ²`, `max cᵢ`, the top-1 vector and a per-head global mean (`scripts/extract_ple_stats_v2.py`, 1.45 GiB `final.npz`). Corpus = frequency corpus + a 550 K-token factual supplement. Variants are scored by student-only PPL in `scripts/eval_ple_variants.py` (one pass over all variants of a set takes ~21 min); none touches the checkpoint (`make_v2p.py` can build one but was never run).

| Variant | base8 | all16 | EN | Row-norm ÷ exact |
| :-- | --: | --: | --: | --: |
| **V0: shipped top-1** | **20.77** | 34.15 | 74.8 | 1.01 |
| top-1 on the augmented corpus | 20.64 | 34.27 | 74.2 | 1.01 |
| A · count-weighted mean | 22.61 | 40.98 | 91.9 | 0.48 |
| B · shrinkage toward 0 (λ = 8 / 32 / 128 / 512) | 22.74 / 23.27 / 25.45 / 33.02 | 40.8 / 41.1 / 46.3 / 59.4 | 93 / 93 / 96 / 124 | 0.44 / 0.36 / 0.24 / 0.14 |
| B · shrinkage toward the head mean (λ = 32 / 128) | 24.39 / 24.88 | 44.6 / 44.9 | 108 / 111 | 0.41 / 0.35 |
| C · sharp mean (weights c²) | 20.76 | 34.85 | 76.0 | 0.69 |
| D · gating, zero when top-1 is not dominant (τ = 0.3 / 0.5 / 0.7) | 24.80 / 33.37 / 50.80 | 44.3 / 61.7 / 94.1 | 106 / 135 / 215 | 0.46 / 0.29 / 0.20 |
| D · gating, mean otherwise (τ = 0.3 / 0.5 / 0.7) | 22.87 / 22.20 / 22.62 | 39.0 / 39.4 / 40.4 | 98 / 89 / 87 | 0.62 / 0.53 / 0.50 |
| **1b · every row rescaled to ‖top-1‖** | | | | |
| A mean | 21.65 | 36.26 | 81.9 | 1.01 |
| A mean at 0.85× | 21.85 | 36.95 | 82.4 | 0.86 |
| B (head-mean, λ = 32) | 24.43 | 43.59 | 108.2 | 1.01 |
| **C sharp** | **20.57** | **33.72** | 73.4 | 1.01 |
| D (τ = 0.5, mean) | 21.65 | 36.01 | 81.1 | 1.01 |

Findings (`artifacts/exp1_ple_variants.json`, `artifacts/exp1b_norm_variants.json`):

1. **No variant beats the shipped top-1 table.** The best result, C-sharp with the norm restored, is 20.57 vs 20.77 (−1 %), which is within the noise: two top-1 tables built from different corpora already differ by 0.6 % (20.64 vs 20.77). The gate for building `v2p` was base8 < 19.5 (the Experiment-1 closure criterion was ≤ 17.3); no variant came close, so `v2p` was not built.
2. **Cosine to the exact vector improves (0.306 → 0.356 for the mean) while PPL gets worse**, so cosine is the wrong proxy here. The `value` branch of the PLE is linear in the embedding (the key and conv branches are normalised), and at equal cosine PPL rises monotonically as the norm falls (the B family: norm 0.44 → 0.14 gives 22.7 → 33.0).
3. **Norm shrinkage explains only part of the mean variants' loss, and not the failure to beat top-1.** Restoring the norm recovers roughly half of it (A: 22.61 → 21.65; D τ = 0.5: 22.20 → 21.65; C: 20.76 → 20.57) but the mean-type variants stay 4 % above top-1, and B-head-mean does not recover at all (24.39 → 24.43).
4. **Conclusion:** within closed-form slot vectors, the top-1 vector of the most frequent colliding n-gram is already at the zero-training ceiling for a table that must share one slot among ~26 teacher rows. The remaining 25 % to the exact PLE (15.73) cannot be obtained by choosing vectors; it needs a trained table (gradient steps). A fresh selection cycle is the other lever and needs ~63 GiB of re-mirroring.

### 7.4 State and what is kept

- **Closed:** the zero-training line (v1 → v2 → PLE slot vectors). v2 is the final zero-training result; `out/Qwen4-9B-v2-BF16` (16.79 GiB) stays intact as the clean seed for a possible healing pass. `out/Qwen4-9B-BF16` (v1) is also untouched.
- **Reproducibility of v2:** `out/Qwen4-9B-v2-BF16` was written by `write_v2.py` from `.tmp/ple_compact_v2_bf16.bin` (0.28 GiB) and the selection files, **not** from `final.npz`. `.tmp/ple_stats_v2/final.npz` (1.45 GiB) and `plan2.npz` (0.64 GiB) were only needed to re-run Experiments 1/1b or `make_v2p.py`; they were **deleted** once the line was closed (the measured results stay in `artifacts/exp1_ple_variants.json` and `artifacts/exp1b_norm_variants.json`). Regenerating them costs one ~2 h, 41 GB streaming sweep (`extract_ple_stats_v2.py`). Kept for evaluating or rewriting v2: `.tmp/ple_compact_v2_bf16.bin` and `.tmp/ple_calib_minimap_v2.pt`.
- **Healing Nivel 1 was run afterwards: see [§8](#8-v3-healing-nivel-1-done).** v2 stays the clean seed: `out/Qwen4-9B-v2-BF16` is byte-identical to its SHA-256 manifest (`artifacts/v2_manifest.json`, taken before the v3 merge and re-checked after) and was set read-only.

### 7.5 Reproduce v2 (all local, CPU, 0 EUR)

```text
scripts/build_calib_v2.py  scripts/build_ple_facts_v2.py     # corpora (datasets-server rows API, no dataset on disk)
scripts/extract_ple_v2.py                                    # compact PLE (run_phase_b_ple.py wraps it)
scripts/stream_stats_v2.py                                   # fused streaming pass over the 35B mirror (stats + teacher eval)
scripts/e1_select_v2.py    scripts/e2_eval_v2.py             # criteria and real-network comparison
scripts/write_v2.py        scripts/quantize_v2.py            # out/Qwen4-9B-v2-BF16, then Q4_K_M with the own norm gate
scripts/battery_v2.py      scripts/v2_orchestrator.py        # 12-prompt battery; deterministic gates (no LLM verdicts)
scripts/extract_ple_stats_v2.py  scripts/eval_ple_variants.py [--norm-set]   # Experiments 1 / 1b
```

## 8. v3: healing Nivel 1 (done)

Design and budget: [`HEALING_N1_DESIGN.md`](../infra/scaleway-train/HEALING_N1_DESIGN.md). Everything below is measured; the verdict is computed by code over JSON ([`artifacts/final_verdict_v3.json`](artifacts/final_verdict_v3.json)).

### 8.1 What was trained

- **Seed:** `out/Qwen4-9B-v2-BF16`. **Trainable: 712,041,216 parameters (7.9 %)**: the compact PLE table (151.8 M), the PLE projections/norms/conv, routers, hyper-connections, attention/DeltaNet/shared-expert norms, and rank-16 LoRA (α = 32) on attention, DeltaNet, shared experts and the 48 fused experts (own implementation; `W_eff = bf16(W + 2·B@A)`, identical to the merge). `embed`, `lm_head`, the QSA indexer and `A_log`/`dt_bias` stay frozen.
- **Per-group learning rates (peak):** PLE table 1e-3 · LoRA 2e-4 · PLE projections 3e-5 · routers 2e-5 · hyper-connections 1e-5 · norms 1e-5, with per-group gradient clipping (1.0), fp32 master weights and fused AdamW. The conservative groups are the ones read by every PLE slot, including those unseen in 24 M tokens.
- **Data (0 EUR of API):** 23.92 M tokens, EN 35 % / ES 20 % / code 20 % / `<think>` 20 % / chat 5 %, de-duplicated against the 16 held-out chunks (zero shared 8-grams for plain-text sources, ≤ 2 % for the two chat-templated sources, zero shared 32-token windows overall).
- **Hardware and cost:** 1× H100 PCIe (`fr-par-2`), `pytorch/pytorch@sha256:1262abc8…` (torch 2.14.1+cu126) + `flash-linear-attention==0.6.1`, ≈ 2,620 tok/s (about 6 % MFU). 200 steps × 65,536 tokens = **13.1 M tokens in 84 min**; the stop rule `success` fired at step 200. Instance time 92 min plus a failed first attempt (3 min, see §8.7): **≈ 4.6 EUR** (catalog rate × measured minutes; the invoice is in the Scaleway console).

### 8.2 Training curve (GPU proxy, bf16, 8 base chunks unless noted)

| Step | base8 | all16 | EN | ES | code | `<think>` |
| :-- | --: | --: | --: | --: | --: | --: |
| 0 (v2, Gate 0 on the H100) | 20.87 | 34.22 | — | — | — | — |
| 25 | 13.38 | — | 49.3 | 24.1 | 8.89 | 3.04 |
| 50 | 11.45 | — | 41.0 | 21.0 | 8.02 | 2.49 |
| 100 | 10.79 | 17.00 | 39.6 | 18.9 | 7.83 | 2.31 |
| 200 | 10.32 | 16.15 | 37.5 | 18.5 | 7.51 | 2.18 |

Gate 0 passed in full: GPU vs CPU-fp32 equivalence +0.5 % (base8 20.872 vs 20.769), peak memory 44.8 GiB, forward/backward finite with a gradient in every group.

### 8.3 Final numbers (authoritative: local CPU fp32 layer-by-layer harness, merged BF16 checkpoint)

| | Teacher 35B-A3B | v1 | v2 | **v3** |
| :-- | --: | --: | --: | --: |
| PPL base8 | 6.92 | 35.45 | 20.77 | **10.30** (1.49× teacher; gate ≤ 17.30) |
| PPL all16 | 7.45 | 63.12 | 34.15 | **16.13** (2.17×) |
| EN · ES · code · `<think>` (2 chunks each) | 12.7 · 11.6 · 3.36 · 4.64 | 153.6 · 31.3 · 17.4 · 18.9 | 74.8 · 32.7 · 14.1 · 5.38 | 37.3 · 18.4 · 7.52 · **2.18** |
| EN extra (8 chunks) | 8.01 | 112.4 | 56.2 | 25.3 (3.15×) |
| Q4_K_M battery (12 prompts): correct / loops | — | 4/12 · 6 | 6/12 · 4 | **10/12 · 0** (gate ≥ 7 · ≤ 2) |

- The merged checkpoint reproduces the LoRA-active GPU model (local base8 10.299 / all16 16.131 vs proxy 10.32 / 16.15): merging into BF16 (`nearest` rounding) costs nothing measurable.
- `out/gguf/Qwen4-9B-v3-Q4_K_M.gguf` is 5.232 GiB; the norm gate passes (154/154). The two battery failures are `chem` (gold → "G") and `widgets` (100 minutes instead of 5): factual/reasoning slips, not degeneration.
- **`COHERENT: true`** (PPL gate, battery ≥ 7/12, loops ≤ 2, norm gate): [`final_verdict_v3.json`](artifacts/final_verdict_v3.json).

### 8.4 Out-of-distribution check (24 chunks × 256 tokens, same harness for v2 and v3)

Split built by [`scripts/build_ood_split.py`](scripts/build_ood_split.py): EN from WikiText-2 *test* (only articles **not** among the 10 of the original held-out, with WikiText artefacts cleaned), ES from Wikipedia (`wikimedia/wikipedia 20231101.es`, random general articles) and Python from the CPython 3.11 standard library; 8 chunks each. **Zero shared 32-token windows with `data_heal/train_ids.npy` and with the 16 held-out chunks** (7 shared 16-token windows, all in code idioms). No teacher number exists for this split (the 35B mirror was deleted), so the comparison is v3 vs v2. The sanity criterion was fixed before measuring: v3 geometric-mean PPL below v2's and no domain more than 5 % worse.

| PPL | EN | ES | code | all 24 |
| :-- | --: | --: | --: | --: |
| v2 | 84.55 | 49.12 | 8.63 | 32.97 |
| **v3** | **33.33** | **19.59** | **4.75** | **14.58** |
| v3 / v2 | 0.39 | 0.40 | 0.55 | **0.44** |

The gain outside the training sources (0.44×) is as large as on the original held-out (0.50× on base8, 0.47× on all16), so it is not only source-specific adaptation. Data: [`artifacts/eval_ood_v2_v3.json`](artifacts/eval_ood_v2_v3.json), [`artifacts/ood/`](artifacts/ood/ood_meta.json).

### 8.5 Instruct sanity (5 prompts outside the battery, greedy, Q4_K_M)

[`scripts/instruct_sanity.py`](scripts/instruct_sanity.py), each prompt in `-rea off`, in the default reasoning mode and (extra) in `-rea on` with a 512-token cap. **4/5 correct**, all answers concise (≤ 22 words) and **direct: none of the 5 short prompts produced a reasoning block** in any of the 3 modes (the default template pre-opens `<think>` in the prompt, so the generated text starts inside it, yet the model answered straight away). Correct: ES planets (8), strict JSON (`{"city": "Rome", "country": "Italy"}`, no fence), `is_even` (valid Python), eggs (2). **Wrong: "Who wrote Don Quixote?" → "William Quixote"** (a factual hallucination; Cervantes expected). **Follow-up with prompts that invite reasoning** (default template, 768-token cap, [`instruct_sanity_v3_q4km_think_hard.json`](artifacts/instruct_sanity_v3_q4km_think_hard.json)): "Think step by step" / "Show your reasoning" prompts do start a reasoning block (`[Start thinking] Okay, let's…`) and it was **not closed within 768 tokens in 2 of 3 cases**; the reasoning itself was coherent and self-checking (17×23 = 391 verified two ways; widgets: 3 minutes), so these runs are cut by the cap, not proven endless. Treat long-reasoning termination as **untested beyond 768 tokens**.

### 8.6 Reservations (read before trusting the numbers)

1. **`<think>` PPL below the teacher's (2.18 vs 4.64, ratio 0.47).** A pruned model should not beat the 35B at modelling the same text. The most likely explanation is adaptation to the OpenR1 distribution and its chat template (the template header and reasoning boilerplate are identical in every training document and in the held-out `<think>` chunks, and the corpus is 20 % OpenR1). It is not evidence of better reasoning, and the gate's base8 ≤ 17.30 is met largely because of `<think>` and code.
2. **The 16 gate chunks share source distributions with the training corpus.** They are de-duplicated (no copied passages) but come from the same kinds of source (Wikipedia-like text, OpenR1 traces, code). §8.4 is the independent check, and it agrees in direction and size; it is still a small split (24 chunks) with no teacher reference.
3. **Residual weaknesses:** English is still 2.9–3.2× the teacher on held-out text, factual recall is shaky (Cervantes), and no standard benchmark was run, so none is claimed.

### 8.7 State, reproduction and what was kept

- **Attempt 1 failed in 154 s (≈ 0.15 EUR):** with the `kernels` package installed, `transformers` kernelizes on `model.train()` and tries to download Hub kernels, which `HF_HUB_OFFLINE=1` blocked. Fixed by `USE_HUB_KERNELS=NO` (the pip `fla` is still used) with a regression test.
- **Kept:** `out/Qwen4-9B-v3-BF16` (16.79 GiB) and `out/gguf/Qwen4-9B-v3-Q4_K_M.gguf`; v1, v2 (BF16 and Q4_K_M) untouched; the trained state (`infra/scaleway-train/results/healn1/heal/heal_state_last.safetensors`, 1.42 GB, SHA-256 `d2f1f613…`) and the step-100 copy; run logs in [`artifacts/healing_n1_run1/`](artifacts/healing_n1_run1/final.json).
- **Scaleway closed:** compute destroyed with 0 servers / 0 volumes / 0 IPs verified by API, then bucket, project and IAM purged; no leftover `aiinfra-*` project or application.
- **Reproduce (CPU, 0 EUR):** `scripts/merge_heal_n1.py --state <heal_state_last.safetensors> --out out/Qwen4-9B-v3-BF16`, `scripts/eval_heal_v3.py`, `scripts/quantize_v2.py --src out/Qwen4-9B-v3-BF16 --tag v3`, `scripts/battery_v2.py`, `scripts/build_ood_split.py` + `scripts/eval_ood.py`, `scripts/instruct_sanity.py`. Training: [`train/`](train/heal_lib.py) + `infra/scaleway-train/run.ps1` (tests in [`tests/test_heal_n1.py`](../tests/test_heal_n1.py)).

### 8.8 Publicación en Hugging Face (hecha)

Un único repo, [`Theunixroot/Qwen4-9B-A3B`](https://huggingface.co/Theunixroot/Qwen4-9B-A3B): `main` = v3 (BF16 + `Q4_K_M`, commit `b73c683`, tag `v3-healed`) y el tag [`v2-zero-train`](https://huggingface.co/Theunixroot/Qwen4-9B-A3B/tree/v2-zero-train) = v2 (commit `6e96068`). Tarjetas en [`hf_cards/README_v3.md`](hf_cards/README_v3.md) ([`v2`](hf_cards/README_v2.md)), script [`scripts/publish_hf.py`](scripts/publish_hf.py) (`--step 1|2`, `--verify`; el token solo se lee del entorno). Verificado por la API: SHA-256 LFS / blob id de cada fichero igual al local, 5 shards v3 sin residuos v2, GGUF solo en `main`. Subida: 6,1 min (paso 1) + 45,6 min (paso 2). El repo se creó con la grafía `Theunixroot` (el token no podía crear `TheUnixRoot`; las URLs no distinguen mayúsculas).

Model card: [`MODEL_CARD_HF.md`](MODEL_CARD_HF.md). Plan: [`qwen4-9B-plan.md`](qwen4-9B-plan.md).

### 8.9 Public standard benchmarks (BF16: GTX 1050 `layer_stream` & Scaleway L40S `vLLM`)

To establish the real downstream gap between `Theunixroot/Qwen4-9B-A3B` and `Qwen/Qwen4-35B-A3B` ([`bench/`](bench/README.md)), the merged BF16 checkpoint (`bc7fad8d…`) was evaluated without re-quantization across two verified harnesses (`14/14` unit tests in [`tests/test_qwen4_bench.py`](../tests/test_qwen4_bench.py)):

1. **Local 2 GB VRAM (`GTX 1050 sm_61`, `--backend layer_stream`, 0 EUR):** layer-by-layer BF16 streaming with CPU-offloaded `DynamicCache` (verified token-identical against full HF forward in `test_layer_stream_parity.py`).
2. **Scaleway `L40S-1-48G` (`pl-waw-2`, `vLLM 0.35.0`, `Qwen4ExpForCausalLM`):** `qwen4_l40s_gpqa_cot` (`gpqa_diamond_cot_zeroshot` with official Qwen4 Thinking Mode: `enable_thinking=True`, `reasoning_effort="high"`, `preserve_thinking=True`, `think_end_token="</think>"`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `max_gen_toks=32768`, `max_model_len=40960`, `max_num_seqs=64`) plus partial Phase-1 tasks from `qwen4_l40s_vllm` (`wikitext`, `arc_challenge`, and 7 BF16 `sanity_prompts.json` at `70.6–85.2 tok/s` single-stream).

| Benchmark | Setup / Hardware | Metric | `Qwen4-9B-A3B` (BF16) | `Qwen4-35B-A3B` (Ref.) | Source |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `gpqa_diamond_zeroshot` (198) | 0-shot MC, GTX 1050 `layer_stream` (`1.19 GiB` VRAM, `2629.3 s`) | `acc_norm` | **29.29% ± 3.24%** (`58/198`) | 86.9% (CoT) | [`gpqa_diamond_zeroshot/results.json`](bench/results/gpqa_diamond_zeroshot/results.json) |
| `gpqa_diamond_cot_zeroshot` (198) | 0-shot CoT (`think=high`, `32K`), L40S `vLLM` (`1816.0 s`, up to `1109 tok/s`) | `lm-eval` `flexible-extract` | **21.21% ± 2.91%** (`42/198`) | **86.9%** | [`gpqa_diamond_cot_zeroshot/results.json`](bench/results/gpqa_diamond_cot_zeroshot/results.json) |
| `gpqa_diamond_cot_zeroshot` (198) | Offline format rescue (`\boxed{X}` / `(X)` / `answer is X`) | Exact Match (rescued) | **28.28%** (`56/198`) | **86.9%** | [`gpqa_cot_format_audit.json`](bench/artifacts/gpqa_cot_format_audit.json) |
| `wikitext` (62) | 0-shot, L40S `vLLM` (`97.8 s`) | `word_perplexity` | **24.38** (`24.377`) | — | [`wikitext/results.json`](bench/results/wikitext/results.json) |
| `arc_challenge` (1172) | 25-shot, L40S `vLLM` (`430.1 s`) | `acc_norm` | **45.05% ± 1.45%** (`40.36%` `acc`) | — | [`arc_challenge/results.json`](bench/results/arc_challenge/results.json) |

- **Format & methodology findings:** `lm-eval`'s `strict-match` scored `0.00%` and `flexible-extract` rejected `52/198` answers as `[invalid]` because `Qwen4-9B-A3B` emits `\boxed{X}` (`147/198` responses) instead of `(X)`. Rescuing `\boxed{X}` yields **28.28%** (`56/198`, with `5/198` char-repeat loops and `11/198` unextracted), close to 0-shot MC (`29.29%`) and random baseline (`25.0%`) — confirming that pruning 208/256 experts + 13.1M-token Level-1 healing does not preserve graduate-level reasoning at 35B levels despite recovering perplexity (`10.30` base8).
- **vLLM GDN+QSA engineering note:** in `vLLM 0.35.0`, aligning QSA attention KV blocks with linear GDN state forces `kv lcm block sizes = 1088` tokens (`worker.log`), preventing prefix-cache reuse on 10-shot prompts shorter than 1088 tokens (`hellaswag` avg ~832 tok/prompt ran full prefill at `~14.4k tok/s`). Conversely, long CoT batch generation (`max_num_seqs=64`) sustained up to **`1,109 output tok/s`** on L40S.
- **Scaleway closure:** `~2.1 EUR` total across L40S runs (`qwen4_l40s_vllm` + `qwen4_l40s_gpqa_cot`), verified `0` servers / `0` volumes / `0` IPs across all zones (`pl-waw-2`, `fr-par-*`, `nl-ams-*`).
