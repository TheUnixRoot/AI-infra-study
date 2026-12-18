---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
library_name: gguf
language:
- en
tags:
- gguf
- ternary
- quantization
- quantization-aware-training
- knowledge-distillation
- hadamard
- llama.cpp
- qwen3.5
---

# Qwen3.5-2B · ternary `PQ2_0` (Hadamard-512 + GPTQ + KL-QAT)

<!-- showcase:start -->
> **Part of the [Edge & MoE Compression Lab collection](https://huggingface.co/collections/Theunixroot/edge-and-moe-compression-lab-gtx-1050-and-low-budget-h100-6b17ede5715c776528152679)** · Code, scripts, raw measurements and the negative results: [`TheUnixRoot/AI-infra-study`](https://github.com/TheUnixRoot/AI-infra-study) on GitHub

**Measured on WikiText-2 test, 32 chunks x 512 tokens, reference = F16 Qwen3.5-2B (PPL 10.65); GTX 1050 2 GB, GPU in P0. The three models are `PQ2_0`, 493.3 MiB.**

| Model | PPL | KLD (mean) | Same top-1 | `tg128` tok/s | Training cost |
| :-- | --: | --: | --: | --: | :-- |
| Untrained ternary (tag `ptq-n3a1`) | 40.59 | 1.294 | 50.9 % | 59.9 | 0 |
| **KL-QAT, 427 steps (`main`, tag `klqat-427`)** | **23.23** | **0.783** | **61.3 %** | 59.8 | ≈ 5.5 EUR (1x H100, 6,716 s, rate x time) |
| `Ternary-Bonsai-2-2B` (PrismML, for reference) | 20.11 | 0.521 | 66.8 % | 59.7 | n/a |

It does **not** reach `Ternary-Bonsai-2-2B`; the PPL error at 32 chunks is about +-0.8. Only WikiText-2 PPL/KLD and a 10-prompt smoke test were measured (no GSM8K/IFEval/MMLU).

```bash
# `PQ2_0` needs the PrismML llama.cpp fork (measured with commit 43f31f4) or our fork; see "How to run" below
llama-cli -m Qwen3.5-2B-N3A1-KLQAT-PQ2_0.gguf -ngl 99 -fa on -c 2048 --temp 0 -n 128 -p "Explain a KV cache in two sentences."
```
<!-- showcase:end -->


**Revisions of this repository**

| Revision | What it holds |
| :-- | :-- |
| **`main`** = tag **`klqat-427`** | the trained model (this card): `PQ2_0`, rotated F16, ternary training pack, metrics |
| tag **`ptq-n3a1`** | the same model **before** training (post-training quantization only): `PQ2_0`, `S_rot.gguf`, metrics (PPL 40.59, KLD 1.294) |

Load one or the other with `revision="klqat-427"` / `revision="ptq-n3a1"`.

`Qwen/Qwen3.5-2B` quantized to **ternary weights {-1, 0, +1} with one fp16 scale per 128 weights** (`PQ2_0`, 2.125 bits per weight, **493.3 MiB**), obtained by:

1. folding a block Hadamard rotation (block 512, explicit signs, `prism.hadamard` v2) into the weights,
2. a ternary GPTQ initialisation (recipe "N3A-1"),
3. **KL-divergence quantization-aware training** against the frozen F16 teacher (427 steps, 1x H100 80 GB, 6,716 s).

This is a research artifact from a learning project, **not a production model**. It is clearly behind the best public ternary model of the same size (see Results) and I do not claim otherwise.

## Files

| File | Size | SHA-256 | What it is |
| :-- | --: | :-- | :-- |
| `Qwen3.5-2B-N3A1-KLQAT-PQ2_0.gguf` | 493.3 MiB | `9eb19e852c19502774ecd761ef4fa615c37c04f6055cd1a26764a629c37e1b8d` | The model to run (`PQ2_0`, `tied_output`, `ssm_alpha`/`ssm_beta` kept F32) |
| `Qwen3.5-2B-N3A1-KLQAT-F16-rot.gguf` | 3.52 GiB | `0c5564a22cd727b62eb388cce8586e23975025137b92599f0d427a12095b35cc` | "Raw" source of the file above: rotated F16 GGUF whose 151 ternary tensors hold exactly `{-d, 0, +d}` (`d` = fp16 scale). `llama-quantize ... PQ2_0` maps it to the `PQ2_0` file with no change (self-check: 14,688,256 groups, 0 with leak, max abs round-trip diff 0.0) |
| `Qwen3.5-2B-N3A1-KLQAT-pack.safetensors` | 1.78 GiB | `b7f2ef1393b9eb2f2f563749b17bc37627810be0a8bd058424d9aabe4149297c` | **The trained result as safetensors** (step 427): for each of the 151 ternary tensors, the int8 ternary levels (`<name>.q`) and the fp16 group scales (`<name>.d`), plus the 169 F32 tensors (norms, SSM parameters). It is exactly what the `PQ2_0` file encodes, before GGUF packaging, and the input of our exporter. It is the model, not an optimizer or latent training state |
| `metrics/` | - | - | Raw JSON: evaluations of this model, the PTQ baseline, `Ternary-Bonsai-2-2B` and the F16 reference (32 chunks), plus the training curve (`train_evals.jsonl`), final report, plan and export self-check |

Quantize command used for the first file:

```
llama-quantize --output-tensor-type pq2_0 --token-embedding-type pq2_0 \
  --tensor-type ssm_alpha=f32 --tensor-type ssm_beta=f32 \
  Qwen3.5-2B-N3A1-KLQAT-F16-rot.gguf Qwen3.5-2B-N3A1-KLQAT-PQ2_0.gguf PQ2_0
```

## How to run

`PQ2_0` and the `prism.hadamard.*` metadata are **not in upstream `llama.cpp`**. Build one of these two forks (both are plain CMake builds of `llama.cpp`):

- **PrismML fork (the reference implementation of `PQ2_0`):** [`PrismML-Eng/llama.cpp`, branch `prism`](https://github.com/PrismML-Eng/llama.cpp/tree/prism). All numbers in this card were measured with commit [`43f31f4`](https://github.com/PrismML-Eng/llama.cpp/commit/43f31f4).
- **Our fork (PrismML + Pascal `sm_61` CUDA kernels for `PQ2_0`):** [`TheUnixRoot/llama.cpp`, branch `prism`](https://github.com/TheUnixRoot/llama.cpp/tree/prism) (commit [`14bb12d`](https://github.com/TheUnixRoot/llama.cpp/commit/14bb12d)). It is the same PrismML code plus extra decode kernels for GTX 10-series GPUs. I have **not** re-measured this specific model with that build; the numbers above come from the PrismML commit.

```
llama-cli -m Qwen3.5-2B-N3A1-KLQAT-PQ2_0.gguf -ngl 99 -fa on -c 2048
```

On a GeForce GTX 1050 (2 GB, Pascal `sm_61`) the whole model is on the GPU and decodes at **59.8 tokens/s** (`llama-bench` `tg128`, GPU in P0, 3 repetitions). Chat template and thinking markers are those of Qwen3.5.

## Results (all measured, WikiText-2 test, 32 chunks of 512 tokens)

Reference for KL divergence and top-token agreement: the F16 `Qwen3.5-2B` (PPL 10.65 on the same chunks). Standard error of the PPL at 32 chunks is about +-0.7 to +-0.8.

| Model (`PQ2_0`, 493.3 MiB) | PPL | KLD (mean) | Same top-1 token | `tg128` GTX 1050 |
| :-- | --: | --: | --: | --: |
| Qwen3.5-2B F16 (reference) | 10.65 | 0 | 100 % | - |
| Starting point: Hadamard + GPTQ ternary, no training ("N3A-1") | 40.59 | 1.294 | 50.9 % | 59.9 tok/s |
| **This model (KL-QAT, 427 steps)** | **23.23** | **0.783** | **61.3 %** | 59.8 tok/s |
| [`prism-ml/Ternary-Bonsai-2-2B`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf) (public ternary model of the same size) | 20.11 | 0.521 | 66.8 % | 59.7 tok/s |

What this says, and does not say:

- KL-QAT removes most of the loss of the untrained ternary model (PPL 40.6 -> 23.2) at the same file size and speed.
- **It does not reach Ternary-Bonsai-2-2B** (20.1): the gap is real at 32 chunks (differences are several standard errors).
- A first run stopped at step 300 gave practically the same score (PPL 23.23, KLD 0.786), so the last 127 steps of this recipe did not help on this metric. More steps with the same recipe are not expected to close the gap.
- Short generation check: 10 fixed prompts, greedy, 128 tokens: 0/10 empty answers. That is a smoke test, **not** a quality benchmark.
- **Not evaluated:** GSM8K, IFEval, MMLU or any downstream task; non-English text; long contexts (> 2k); tool use. Only WikiText-2 PPL/KLD and the smoke test above were measured.

## Starting from this model

- **Rebuild the rotated F16 GGUF from the safetensors** (this is the command that produced the file above; the template is `S_rot.gguf` from the `ptq-n3a1` revision, which supplies the tokenizer and `prism.hadamard` metadata):

```
python b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b/klqat_export.py   --pack Qwen3.5-2B-N3A1-KLQAT-pack.safetensors --template-gguf S_rot.gguf --out Qwen3.5-2B-N3A1-KLQAT-F16-rot.gguf
```

- **Continue training from this result:** the trained rotated F16 GGUF has the same format as the `S_rot.gguf` that initialised our run (ternary levels times an fp16 scale per group of 128, in the rotated basis), so it should be usable as `--student-gguf` of `klqat_train.py` (teacher: the original F16 `Qwen3.5-2B`) with a fresh optimizer. **I have not run that continuation**; treat it as untested. No latent weights or optimizer state are published.

## Training recipe

- Student: `PQ2_0` straight-through estimator with the exact `PQ2_0` grid (fp16 scales), latent weights in bf16, Adam in fp32 (learning rates: latents 5e-5, scales 1e-4, norms 1e-5, SSM 1e-5; 20 warm-up steps; clip 1.0).
- Loss: `0.85 * T^2 * KL(teacher || student) + 0.15 * CE`, temperature 2, teacher = frozen F16 `Qwen3.5-2B`. 427 steps x 32 rows x 2,048 tokens (about 28 M tokens). Seed 1234.
- Data (27.99 M training tokens, equal mix of four domains, deduplicated against the held-out and OOD sets): `HuggingFaceFW/fineweb-edu` (ODC-By), `codeparrot/github-code-clean` (Apache-2.0 dataset, files filtered to permissive licenses), `HuggingFaceTB/smoltalk` (Apache-2.0; some subsets carry the licenses of their original sources), `nvidia/OpenMathReasoning` (CC-BY-4.0). Held-out/OOD evaluation sources (WikiText-2 test, GSM8K test) never enter training.
- Compute: 1x H100 80 GB, 6,716 s, about 5.5 EUR.

## Intended use and limits

Research and teaching material on extreme (ternary) quantization and on the KL-QAT recipe; local inference on very small GPUs. Inherits all the limitations and the Apache-2.0 license of `Qwen/Qwen3.5-2B`. The training data includes CC-BY-4.0 and ODC-By material; attribution to those sources applies. Outputs can be wrong, and quality is clearly below the F16 model.

## Reproduce

Code, scripts, raw measurements and the full write-up (including the negative and the unremarkable results) live in the project repository: [`TheUnixRoot/AI-infra-study`](https://github.com/TheUnixRoot/AI-infra-study) (`b3_1_hadamard_bonsai/`, `artifacts/b3_1_klqat_prep/`, section 14 of `INFORME_RESULTADOS.md`). The `llama.cpp` builds are in [`PrismML-Eng/llama.cpp`](https://github.com/PrismML-Eng/llama.cpp/tree/prism) and [`TheUnixRoot/llama.cpp`](https://github.com/TheUnixRoot/llama.cpp/tree/prism) as above. The base model is [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B); the comparison model is [`prism-ml/Ternary-Bonsai-2-2B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf).
