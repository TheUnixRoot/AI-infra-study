---
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/LICENSE
base_model:
  - unsloth/Qwen3.5-4B-GGUF
  - unsloth/Qwen3.5-4B-MTP-GGUF
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: text-generation
language:
  - en
  - es
  - zh
tags:
  - gguf
  - llama.cpp
  - qwen3_5
  - imatrix
  - mixed-precision
  - quantized
  - 2-bit
  - iq2_xxs
  - mtp
  - speculative-decoding
  - draft-mtp
  - pascal
  - sm_61
  - gtx-1050
  - hardware-in-the-loop
---

# Qwen3.5-4B Exp 007 (Hardware-in-the-Loop Mixed PTQ for 2 GB Pascal VRAM, Standard + Native MTP)

<!-- showcase:start -->
> **Part of the [Edge & MoE Compression Lab collection](https://huggingface.co/collections/Theunixroot/edge-and-moe-compression-lab-gtx-1050-and-low-budget-h100-6b17ede5715c776528152679)** · Code, scripts, raw measurements and the negative results: [`TheUnixRoot/AI-infra-study`](https://github.com/TheUnixRoot/AI-infra-study) on GitHub

**Measured on a GTX 1050 2 GB (Pascal `sm_61`), `-ngl 99 -c 2048 -fa on`, KV `f16`. Reference: BF16. `dev` split; same harness for the three rows.**

| Model | File (MiB) | PPL dev | KLD dev | Same top-1 | `tg128` tok/s | Peak VRAM | Cost |
| :-- | --: | --: | --: | --: | --: | --: | :-- |
| Uniform `IQ2_XXS` + `Q3_K` embedding (baseline) | 1310.83 | — | 0.6493 | 65.52 % | 18.76 | 1752 MiB | — |
| **Exp 007, mixed PTQ (this repo)** | 1447.70 | **15.7895** | **0.4382** (-32.5 %) | 69.64 % | 18.58 | 1860 MiB | 0 EUR GPU; 0.99 EUR of LLM API for the search loop |
| `Ternary-Bonsai-2-4B` (PrismML, for reference) | **1215.59** | 20.0573 | 0.4697 | **70.16 %** | **32.10** | 1897 MiB | n/a |

Lower perplexity and KLD than `Ternary-Bonsai-2-4B` on `dev`, but it is **larger and about 1.7x slower** at decode. The MTP file (1491.35 MiB) peaks at 1938-1946 MiB at `-c 2048` on this card.

```bash
llama-server -m Qwen3.5-4B-Exp007-IQ2_XXS-mix.gguf -ngl 99 -c 2048 -ctk f16 -ctv f16 -fa on --jinja --reasoning off
```
<!-- showcase:end -->


Hardware-constrained mixed-precision GGUF quantizations of **`Qwen/Qwen3.5-4B`** engineered and verified directly against a real **2 GB NVIDIA GeForce GTX 1050 (`sm_61`, Pascal GP107, 112 GB/s GDDR5)** under Windows WDDM + CUDA 12.6 (`llama.cpp` Docker), keeping **all layers on GPU (`-ngl 99`)** at **`-c 2048`** with **`f16` KV cache** inside a strict `< 2 GB` VRAM envelope.

Rather than optimizing disk bits-per-weight blindly, these recipes were discovered through an **audited autonomous optimization loop (Worker + Auditor + Sealed Dev Oracle + Blind Heldout Validator)** costing **`0.9867 EUR`** total API spend, minimizing **KL divergence against BF16** subject to coupled physical gates (`VRAM peak <= 1900 MiB`, `tg128 >= 18.0 tok/s`, `SameTop >= 60%`, zero silent CPU offload).

Full source code, sealed evaluators, raw JSON artifacts, and the technical report in Typst are open-source in:
- **Repository:** [`TheUnixRoot/AI-infra-study`](https://github.com/TheUnixRoot/AI-infra-study/tree/main/b3_3_qwen35_4b_mix)
- **Typst Technical Report (Web & PDF):** [B3.1d Mixed-Precision & MTP Report](https://campus.theunixroot.dev/docs/campus/curso3/b3-1d-qwen35-4b-mix-mtp-informe/)

---

## 1. Included Artifacts & Checksums

Both GGUF models use the **exact same `Exp 007` trunk** (`blk.0..31` + `token_embd` quantized with `imatrix_qwen35_4b.dat` from BF16), and differ only in the presence of the native **`blk.32.*` Multi-Token Prediction (MTP)** block:

| File | Quant Source (`BF16`) | Tensors | Size | `SHA-256` | Purpose |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `Qwen3.5-4B-Exp007-IQ2_XXS-mix.gguf` | [`unsloth/Qwen3.5-4B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) (`Qwen3.5-4B-BF16.gguf`) | `426` | `1447.70 MiB` (`1,518,025,856 B`) | `2f303f1bcac0cd8421b5bc21836e78d6cc7026d44e5aaaef36e4552d5566eb90` | Standard decode (`-ngl 99 -c 2048 -ctk f16 -ctv f16`), lowest VRAM (`1860–1877 MiB`) |
| `Qwen3.5-4B-Exp007-MTP-IQ2_XXS-mix.gguf` | [`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF) (`Qwen3.5-4B-BF16.gguf`) | `441` (`+15` `blk.32.*`) | `1491.35 MiB` (`1,563,791,648 B`) | `4e7b160cb1a7bd10b273b0bc3a70d2e1830ef45c2f273bf0d4e54e124d9e47b3` | Native `--spec-type draft-mtp` speculative decode at `-c 2048 f16` (`21.7–21.9 tok/s`) without PCIe spill |
| `imatrix_qwen35_4b.dat` | Computed from `BF16` (`96 × 512` mixed prose/code/chat) | — | `6.92 MiB` | — | Importance matrix used for both quantizations |
| `recipe_exp007.json` | — | — | — | — | Exact `--tensor-type` specification |

---

## 2. Quantization Recipe (`Exp 007` + Mixed MTP Head)

`Qwen3.5-4B` is a hybrid **`24 Gated DeltaNet + 8 GQA`** model (`32` trunk layers) with **tied embeddings** (`token_embd.weight` shared with `lm_head`). Protecting recurrent output projections and extreme `ffn_down` layers captures ~80% of recoverable accuracy within 2 GB VRAM:

- **Base type:** `IQ2_XXS` (with `imatrix_qwen35_4b.dat`, 96 chunks × 512 tokens: WikiText prose, C++/CUDA/Python snippets, `<|im_start|>` chat/JSON)
- **Tied token embedding / `lm_head`:** `Q3_K` (`--token-embedding-type Q3_K`)
- **All attention V / output & DeltaNet output projections:** `attn_v.weight=Q4_K`, `attn_output.weight=Q4_K`, `ssm_out.weight=Q4_K`
- **Extreme layer MLP down-projections (U-shaped sensitivity):** `blk.(0|1|2|3|4|5|6|25|26|27|28|29|30|31).ffn_down=IQ3_XXS`
- **MTP Variant (`blk.32.*`, `MTP` file only, evaluated first in `llama-quantize`):**
  - `^blk\.32\.(nextn\.eh_proj|attn_v|attn_output)\.=Q4_K` (`26.2M` critical fusion/attention projections)
  - `^blk\.32\.=Q2_K` (`94.4M` heavy Q/K and FFN weights — saves ~`21 MiB` vs uniform `Q4_K` so `-c 2048 f16` stays inside physical 2 GB GDDR5 under WDDM)

> **Important `llama-quantize` note:** In `llama.cpp` `qwen35` GGUFs, the MTP layer is stored as `blk.32.*` (`nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm`, `nextn.shared_head_norm`, `attn_*`, `ffn_*`), **not** `mtp.*`. Because `llama-quantize` applies the first matching `--tensor-type` rule, `^blk\.32\...` rules must appear **before** general `attn_v`/`attn_output` rules.

---

## 3. Benchmarks & Verification (GTX 1050 2 GB, `sm_61`, Docker CUDA 12.6)

### 3.1 Trunk Accuracy & Speed (`12 × 512` disjoint WikiText-2 splits vs `Qwen3.5-4B-BF16`)

| Model | Method | Size (MiB) | `dev` PPL (↓) | `dev` KLD vs BF16 (↓) | `dev` SameTop | `heldout` PPL (↓) | `heldout` KLD (↓) | `tg128` (`tok/s`) | VRAM Peak | Prompts (`temp=0`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Qwen3.5-4B` Baseline | Uniform `IQ2_XXS` + `embd=Q3_K` | `1310.83` | — | `0.6493` | `65.52 %` | — | `0.8541` | `18.76` | `1752 MiB` | `3/3` |
| **`Exp 007` (Uploaded)** | **Mixed PTQ (`imatrix`, `0.99 €`)** | `1447.70` | **`15.7895`** | **`0.4382`** (`-32.5 %`) | `69.64 %` | **`9.7664`** | `0.6206` | `18.44–18.58` | `1860–1877 MiB` | **`4/4` / `5/5`** |
| `Ternary-Bonsai-2-4B` | QAT TPU + Hadamard `PQ2_0` | `1215.59` | `20.0573` | `0.4697` | **`70.16 %`** | `10.3491` | **`0.5609`** | **`32.10`** (`67.8` MTP `sm_61`) | `1897 MiB` | `4/4` |

### 3.2 Controlled MTP Head Ablation (`blk.32.*` only, Exp 007 trunk invariant)

Verified on `llama-server` (`-ngl 99 -fa on`, 5 deterministic prompts, `--spec-draft-n-max 2`). All variants measured **`KLD dev = 0.438178`**, **`SameTop = 69.641 %`**, and **`PPL dev = 15.7895`**.

| `blk.32.*` Quant | File Size (MiB) | Runtime (`ctx / KV`) | Prefill (`tok/s`) | Decode (`tok/s`) | Draft Accept | Peak VRAM | Notes |
| :--- | ---: | :--- | ---: | ---: | :---: | ---: | :--- |
| **No MTP (`Exp 007`)** | `1447.70` | `-c 2048 -ctk f16` | `150.52` | `18.43` | — | `1877 MiB` | Uploaded non-MTP GGUF |
| `Q4_K` (all `blk.32`) | `1512.44` | `-c 1024 -ctk f16` | `132.28` | **`22.36`** (`+21.3 %`) | `64.70 %` | `1952 MiB` | Spills across PCIe at `-c 2048` (`8.73 tok/s`) |
| `Q3_K` (all `blk.32`) | `1497.17` | `-c 2048 -ctk q4_0` | `131.81` | **`22.43`** (`+21.7 %`) | **`65.38 %`** | `1947 MiB` | Best with quantized KV (`q4_0`); spills at `-c 2048 f16` |
| **`Mix Q4_K+Q2_K` (Uploaded MTP)** | `1491.35` | **`-c 2048 -ctk f16`** | **`130.81–135.07`** | **`21.72–21.85`** (`+18 %`) | `59.97 %` | `1938–1946 MiB` | **Best `-c 2048 f16` MTP fit without PCIe spill** |
| `Q2_K` (all `blk.32`) | `1485.49` | `-c 2048 -ctk f16` | `133.79` | `20.15` (`+9.3 %`) | `51.14 %` | `1950 MiB` | Lower draft acceptance drops net speedup |

*Note on MTP speedup ceiling:* On Pascal `sm_61` GPUs with only 2 GB VRAM (WDDM reserves ~250–400 MiB for host compositor/runtime), keeping `n_max=2` avoids draft-batch allocation spill (`n_max=3` triggers PCIe fallback even at `-c 1024`). Multi-column verification (`ncols=3`) runs through `mmvq` unpacking `IQ2_XXS`/`IQ3_XXS` codebooks per column rather than `mmq`/`cuBLAS`, yielding a consistent **~18 % real end-to-end gain** without altering trunk logits.

---

## 4. Usage with `llama.cpp`

### Standard Model (`Qwen3.5-4B-Exp007-IQ2_XXS-mix.gguf`)
```bash
llama-server \
  -m Qwen3.5-4B-Exp007-IQ2_XXS-mix.gguf \
  -ngl 99 -c 2048 -ctk f16 -ctv f16 -fa on \
  --jinja --reasoning off
```

### MTP Speculative Model (`Qwen3.5-4B-Exp007-MTP-IQ2_XXS-mix.gguf`, requires `llama.cpp` with `--spec-type draft-mtp`)
```bash
llama-server \
  -m Qwen3.5-4B-Exp007-MTP-IQ2_XXS-mix.gguf \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  -ngl 99 -c 2048 -ctk f16 -ctv f16 -fa on --parallel 1 \
  --jinja --reasoning off
```
*(On GPUs with `>= 4 GB` VRAM, `--spec-draft-n-max 3` and larger `-c` work without WDDM spill; on strict 2 GB WDDM GPUs, keep `--spec-draft-n-max 2` and `-np 1`.)*

---

## 5. License & Acknowledgments

- **License:** **`Apache-2.0`**, inherited cleanly from upstream [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) (Qwen Team / Alibaba Cloud) and Unsloth's BF16 GGUF exports ([`unsloth/Qwen3.5-4B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), [`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)).
- **Limitations:** Calibrated on 96 × 512 mixed prose/code/chat chunks; extremely aggressive 2-bit base quantization (`~2.8–2.9 bpw`) trades factuality on long-tail trivia for 2 GB VRAM residency. See [`INFORME_RESULTADOS.md`](https://github.com/TheUnixRoot/AI-infra-study/blob/main/INFORME_RESULTADOS.md) for full methodology and failure modes.
