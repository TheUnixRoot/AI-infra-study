# B3.4 · Qwen4-9B-BF16: zero-training weight surgery on `Qwen/Qwen4-35B-A3B`

Reproducible pipeline that turns the 35B-A3B MoE checkpoint into a standalone **9.0B-parameter BF16 text model**. It uses no gradient steps, no re-quantization, and no full 114 GB download. The model is built by streaming tensors over HTTP Range requests and slicing them.

> **Honest status (final for the zero-training line, 2026-12-06):** the surgery is bit-exact and the checkpoints load and generate in llama.cpp, but **neither version is coherent**. **v1** chose the 48 experts per layer with the wrong statistic (summed softmax mass over all 256 experts, see [§3](#3-router-selection)). **v2** fixed the criterion and the calibration corpus and cut held-out PPL by 46 %, yet it is still **3.0× the teacher** and fails the coherence gate (`COHERENT: false`, [§7](#7-v2-and-closure-of-the-zero-training-line)). Nothing has been healed (no gradient step). This is a systems and engineering result, not a quality result. The next step, if approved, is a designed-but-not-run healing pass: [`HEALING_N1_DESIGN.md`](../infra/scaleway-train/HEALING_N1_DESIGN.md).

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
- **Designed and prepared, not run:** healing Nivel 1 on a rented H100, [`HEALING_N1_DESIGN.md`](../infra/scaleway-train/HEALING_N1_DESIGN.md) (0 EUR so far; no instance, no `terraform apply`, no upload). Everything that can be built and checked on CPU is in the repo and covered by [`tests/test_heal_n1.py`](../tests/test_heal_n1.py): the training package [`train/`](train/heal_lib.py) (custom LoRA incl. the fused experts, per-group LR, fp32 master weights, chunked CE, stop rules, Gate 0), the 24 M-token corpus builder [`scripts/heal_n1_data.py`](scripts/heal_n1_data.py), the merge onto v2 [`scripts/merge_heal_n1.py`](scripts/merge_heal_n1.py) (writes a **new** `Qwen4-9B-v3-BF16`, never v1/v2) and the `run.ps1 -Stage` upload step. Parameter and VRAM budget: [`scripts/healing_budget.py`](scripts/healing_budget.py), [`artifacts/healing_n1_budget.json`](artifacts/healing_n1_budget.json).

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

Model card: [`MODEL_CARD_HF.md`](MODEL_CARD_HF.md). Plan: [`qwen4-9B-plan.md`](qwen4-9B-plan.md).
