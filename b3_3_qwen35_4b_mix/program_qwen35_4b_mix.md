# Programa de Investigación Autónoma (`research_chatroom` · Precisión Mixta Qwen3.5-4B en GTX 1050 2 GB)

> **SOLO EDITABLE POR HUMANOS.** El Worker y el Auditor leen este archivo como contrato inmutable de la sesión.

## 1. Objetivo y métrica única

- **Objetivo:** optimizar una receta declarativa de cuantización mixta (`imatrix` + `--tensor-type`) partiendo del checkpoint base **`Qwen3.5-4B-BF16.gguf`** para que el modelo quepa entero en GPU (`-ngl 99`) con contexto `c = 2048` y KV cache en `f16`, minimizando la divergencia KL frente al BF16 original.
- **Archivo objetivo (`--target-file`):** `b3_3_qwen35_4b_mix/recipe_qwen35_4b_mix.py`
- **Contrato obligatorio (`get_quant_recipe() -> dict`):**
  - `base_type`: uno de `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ2_M`, `Q2_K`, `Q2_K_S`, `IQ3_XXS`, `IQ3_XS`.
  - `token_embd_type`: tipo GGML soportado por nuestro `llama-quantize` (`Q4_K`, `Q5_K`, `Q6_K`, `Q3_K`, `IQ3_S`, etc.).
  - `output_type`: debe coincidir con `token_embd_type` cuando `token_embd.weight` es atado (`tied`).
  - `tensor_rules`: lista ordenada de tuplas `(regex_tensor, ggml_type)` pasadas como `--tensor-type <regex>=<type>`.
  - `use_imatrix`: `bool` (`True` por defecto).
- **Métrica física principal:** `mean_kld` sobre `logits/dev_base.kld` (12 chunks × 512 tokens) con **`higher_is_better: false`** (minimizar KLD).
- **Quality gate obligatorio (todo debe cumplirse):**
  - `-ngl 99 -c 2048` con KV cache en `f16` sin OOM ni offload parcial/silencioso a CPU.
  - **`vram_peak_mib <= 1900`** medido realmente vía `nvidia-smi`.
  - **`tg128 >= 18.0` tok/s** en `llama-bench` (`-p 128 -n 128 -ngl 99 -fa 1 -ctk f16 -ctv f16`).
  - **`same_top >= 60.0 %`** y `mean_kld` finito.
- **Umbral mínimo de mejora (`--min-gain-pct`):** `2.5 %` de reducción en `mean_kld`.

## 2. Límites físicos del hardware y referencias reales a batir

- **GPU local:** NVIDIA GeForce GTX 1050 (`sm_61`, Pascal), **2048 MiB VRAM total**, `112 GB/s` DRAM pico, sin Tensor Cores.
- **KV cache en `f16` (obligatorio en `sm_61`):** en híbridos Qwen3.5 (Gated DeltaNet + GQA), solo las capas GQA mantienen KV cache (~25–30 % de capas); usar KV `f16` evita el coste ALU de desquantizar bloques `q4_0` en FlashAttention Pascal.
- **Referencias medidas del estudio en esta misma GTX 1050 (`2 GB VRAM`):**
  - **`Qwen3.5-2B Q4_K_M` (control `f16`):** `PPL = 13.97`, `KLD = 0.0421`, `SameTop = 89.36 %`, `tg128 = 36.21 tok/s`, `VRAM = 1883 MiB`.
  - **`Ternary-Bonsai-2-4B` (QAT + Hadamard `PQ2_0`, `1.187 GiB`):** `tg128 = 49.25 tok/s` (`56.22 tok/s` MTP), `VRAM = 1849–1939 MiB`.
- **Anatomía del modelo base:** inspeccionar `b3_3_qwen35_4b_mix/anatomy_qwen35_4b.json` (capas GQA vs. Gated DeltaNet `ssm_*`, embeddings atados).

## 3. Hipótesis físicas recomendadas

1. **Trade-off `token_embd` (atado a `lm_head`) vs. decoder:** comparar `token_embd` en `Q4_K`/`Q5_K`/`Q6_K` frente a bajarlo (`Q3_K`/`IQ3_S`) para liberar ~100–250 MiB de VRAM y subir capas del decoder a `IQ2_M`/`IQ3_XXS`.
2. **Protección asimétrica por sensibilidad y bloque:** mantener primera (`blk\.0\.`) y última capa (`blk\.N-1\.`), junto con proyecciones críticas (`attn_v`, `attn_output`, `ssm_out`, `ffn_down`), en `IQ3_XXS`/`IQ3_XS`/`Q3_K`/`Q4_K` mientras proyecciones más redundantes de capas medias (`ffn_up`, `ffn_gate`, `ssm_in`) bajan a `IQ2_XXS`/`IQ2_XS`.
3. **Punto dulce de densidad bpw con `imatrix`:** explorar la frontera entre `IQ2_XXS` (`2.06 bpw`), `IQ2_XS` (`2.31 bpw`), `IQ2_S` (`2.50 bpw`) y `IQ3_XXS` (`3.06 bpw`) maximizando bits útiles bajo el techo estricto de `1900 MiB` VRAM pico.

## 4. Callejones sin salida prohibidos

- Partir de un GGUF ya cuantizado (`Q4_*` u otro) en lugar de `Qwen3.5-4B-BF16.gguf`.
- Hacer offload silencioso a CPU (`-ngl < 99`) o reducir contexto debajo de `c = 2048` / KV `q4_0`.
- Desactivar `use_imatrix` salvo como ablación controlada explícita.
- Modificar archivos fuera de `b3_3_qwen35_4b_mix/recipe_qwen35_4b_mix.py`.
