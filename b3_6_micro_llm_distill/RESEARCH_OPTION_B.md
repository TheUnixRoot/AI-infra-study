# B3.6 · Investigación Opción B: Micro-LLMs Especialistas (0.8B–4B) Destilados desde `Qwen4-35B-A3B`

> **Estado:** informe técnico de investigación (0 EUR de gasto, solo lectura sobre el repositorio existente).  
> **Modelo de costes reproducible:** [`cost_model.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/cost_model.json).  
> **Regla de rigor:** todas las cifras históricas del proyecto están etiquetadas como **`[MEDIDO]`** con enlace a su artefacto real; las proyecciones de rendimiento, VRAM y presupuesto de Opción B se etiquetan explícitamente como **`[ESTIMACIÓN ANALÍTICA]`** o **`[FUENTE EXTERNA HF/LITERATURA]`**.

---

## Resumen ejecutivo

La poda estructural MoE sobre `Qwen4-35B-A3B` choca con un suelo físico rígido: conservar el esqueleto completo de 40 capas (`Gated DeltaNet + Qwen Sparse Attention`), el `shared_expert` y la tabla PLE (`0,30–6,14 GB` BF16) obliga a ejecutar ~3B parámetros activos por token incluso tras cortar el 44–81 % de los expertos. En las mediciones reales ya ejecutadas del repositorio:
- **`1b` (`Qwen4-20B-A3B K=144`, `B_c=1,5M`):** cae de **`68,65 %`** (`35B`) a **`34,32 %`** en `macro_qa` (`-34,33 pp`, IC95 `[-36,40; -32,21]`), con colapso total en código (**`0,00 %`** en `HumanEval` y `MBPP` frente a `92,07 %` / `83,66 %` del 35B) y **`-18,00 pp`** en `FinQA` (`46,67 % → 28,67 %`), además de consumir **`38,70 GiB`** VRAM en FP8 sobre L40S (inviable en L4 24 GB) y generar a **`1.064,2 tok/s`** batched (`gen_s = 467,34 s` vs `126,11 s` del 35B en H200).
- **`b3_4 v3` (`Qwen4-9B-A3B K=48`):** incluso tras curar `13,1M` tokens en H100 (`~4,6 EUR`), `GPQA-diamond` se quedó en **`28,28 %` CoT / `29,29 %` MC** frente al **`86,9 %`** del 35B.

**Tesis central verificada para Opción B:**
1. **Estudiante base recomendado:** **`Qwen/Qwen3.5-4B`** (Apache-2.0, `4,21B` texto / `4,70B` total) como candidato principal de calidad, y **`Qwen/Qwen3.5-2B`** (Apache-2.0, `1,88B` texto / `2,30B` total) como variante ligera/edge para `GTX 1050 2 GB`.
2. **Ventaja decisiva de tokenizador (verificada en disco):** [`README-tokenizer.md`](file:///d:/qwen/AI-infra-study/b3_4_qwen4_9b_surgery/models/qwen4_35b_meta/README-tokenizer.md) de `Qwen4-35B-A3B` confirma textualmente que **Qwen4 comparte exactamente el mismo vocabulario BPE (`248.320` tokens) que la serie `Qwen3.5`**, incluidos los IDs especiales `248044..248069` (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`). Esto habilita **destilación KL token-a-token directa** usando logits Top-64 cacheados del 35B (`384 B/token` sin comprimir), sin mapeo de vocabulario ni pérdida por desalineación léxica.
3. **Economía de servido en Modal (Arquitectura B1: `Qwen3.5-4B` + 8 LoRAs en 1× L4 24 GB a `0,74 USD/h`):**
   - `Qwen3.5-4B` FP8 (`~4,55 GB`) + 8 LoRAs `r=32` (`~0,91 GiB` totales frente a **`~10,55 GiB`** para 8 LoRAs `r=16` solo de expertos en el `20B K=144`) dejan **`~14,5 GiB` libres de KV-cache** en **1× L4 (24 GB)**.
   - El presupuesto de demo de `8 USD/mes` pasa de **`4,02 h` (`~47` arranques fríos)** en L40S (`20B`, `0,169 USD/wake`) a **`10,81 h` (`~308` arranques fríos)** en L4 (`0,026 USD/wake`), es decir, **`2,69×` más horas activas** y **`~6,5×` más despertares** por dólar.
4. **Coste de entrenamiento dentro del crédito Starter (`30 USD/mes`):** escalar Opción B a los **8 dominios** (generación `synth_qa` + caché Top-64 en H200 + 8 LoRAs en L40S + `gen_eval` unificado) cuesta **`~15,53 USD`** en **un solo mes**, frente a **`~100–120 USD` en 4 meses** del plan completo de poda/healing de Opción A.
5. **Veredicto honesto:** Opción B no sustituye ciegamente a un 20B en memoria factual enciclopédica de cola larga ni en lenguas minoritarias, pero sí puede **igualar o superar al 20B podado en código, seguimiento de formato, razonamiento acotado, coste por dólar y despliegue local/edge**, y convierte el proyecto en una comparativa científica mucho más fuerte para CV/portfolio (**Poda MoE vs. Destilación Micro-LLM bajo presupuesto fijo**). Un piloto de **2 dominios** (`CODIFICACION` + `FINANZAS` o `LONGEVIDAD`) cabe completo en **`3,84–7,24 USD`**.

---

## 0. Auditoría base del repositorio (solo lectura, datos reales)

Antes de diseñar Opción B, se auditaron los artefactos y códigos fuente de `b3_5_qwen4_ladder`, `b3_1_*`, `b3_2_*`, `b3_3_*`, `b3_4_*`, `infra/modal-train` y `topology-moe-gateway`.

### 0.1 Mediciones actuales de `b3_5_qwen4_ladder` y `b3_4`
- **G0 y PLE (`[MEDIDO]`):** en [`measurements.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/measurements.json) y [`gate_verdicts.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/gate_verdicts.json), el profesor `Qwen4-35B-A3B` obtuvo `ppl_base8.0 = 6,922` (`G0` PASS) y `teacher_ppl = 6,5903` en el `eval_ids.npy` de 8 dominios ([`ladder_eval_1b.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/ladder_eval_1b.json)). El barrido `G-PLE` seleccionó `B_c = 1.500.000, τ = 1` (`6,144 GB` BF16, `kl.1a = 0,15724`), y `G-K` eligió **`K = 144`** (`kl = 0,27399` vs `0,3401` de `K = 128`).
- **Carril generativo `0` vs `1b` (`[MEDIDO]`):** sobre el paquete fijo [`gen_pack_header.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/gen_pack_header.json) (`2.195` ítems, `sha256: b3aa135c...`), [`score_gen_0.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/score_gen_0.json) y [`score_gen_1b_vs_0.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/score_gen_1b_vs_0.json) muestran:

| Suite / Dominio | N ítems | `0` (`35B-A3B` FP8, H200) | `1b` (`20B K=144` FP8, L40S) | Δ (`1b - 0`) | Fuente |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `humaneval` | 164 | **92,07 %** | **0,00 %** | **-92,07 pp** (`p = 7e-46`) | [`score_gen_1b_vs_0.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/score_gen_1b_vs_0.json) |
| `mbpp` | 257 | **83,66 %** | **0,00 %** | **-83,66 pp** (`p = 3,8e-65`) | [`score_gen_1b_vs_0.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/score_gen_1b_vs_0.json) |
| `finqa` | 300 | **46,67 %** | **28,67 %** | **-18,00 pp** (`p = 2,7e-8`) | [`score_gen_1b_vs_0.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/score_gen_1b_vs_0.json) |
| `headqa_es` | 400 | **83,25 %** | **73,75 %** | **-9,50 pp** (`p = 5,1e-5`) | [`score_gen_1b_vs_0.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/score_gen_1b_vs_0.json) |
| `medmcqa` | 400 | 56,75 % | 56,00 % | -0,75 pp (n.s.) | [`score_gen_1b_vs_0.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/score_gen_1b_vs_0.json) |
| `mmlu_prox_es` | 400 | 49,50 % | 47,50 % | -2,00 pp (n.s.) | [`score_gen_1b_vs_0.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/score_gen_1b_vs_0.json) |
| **Macro-QA global (6 suites)** | 1.921 | **68,65 %** | **34,32 %** | **-34,33 pp** `[-36,40; -32,21]` | [`score_gen_1b_vs_0.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/score_gen_1b_vs_0.json) |

- **Coste y telemetría real de Modal (`[MEDIDO]`):** según [`ledger.jsonl`](file:///d:/qwen/AI-infra-study/infra/modal-train/ledger.jsonl), [`gen_0_meta.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/gen_0_meta.json), [`gen_1b_meta.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/gen_1b_meta.json) y [`synth_qa_filter_report.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/synth_qa_filter_report.json):
  - `gen_eval_0_synth` (H200 FP8): cargó en `187,72 s`, ocupó `126.109 MiB` (`~123,2 GiB`) VRAM + `69.920 MiB` (`~68,3 GiB`) RAM host, generó los 2.195 ítems (`603.890` tokens prompt + `311.148` tokens salida = **`2.467,3 tok/s`** batched) en `126,11 s` **y** sintetizó `1.159` pares QA+`<think>` limpios desde `718` docs (`0` duplicados, `0` contaminaciones) por **`1,45 USD` reales**.
  - `gen_eval_1b` (L40S FP8): cargó en `215,10 s`, consumió **`39.630 MiB` (`38,70 GiB`) VRAM** + `12.255 MiB` RAM host dejando **`16,82 GiB`** libres de KV sin LoRA, y generó los 2.195 ítems (`497.357` tokens de salida = **`1.064,2 tok/s`** batched) en `467,34 s` por **`0,45 USD` reales**.
  - **S0-probe (`[MEDIDO]`):** en [`s0_probe_vllm.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/artifacts/s0_probe_vllm.json) (`9B v3` en L40S FP8), `SGLang` quedó cerrado (`G-S0-sglang = all_domains_vllm`), `vLLM` ignoró `mlp.gate` (`G-S0-gate`) y activar un solo LoRA `r=8` en el `9B` (`5.760` módulos de expertos) redujo el KV libre en **`2,29 GiB`** (`27,28 → 24,99 GiB`).

### 0.2 Experiencia previa entrenando y sirviendo micro-LLMs (`b3_1_*`, `b3_3_*`, `b3_4_*`)
- **`Qwen3.5-2B` KL-QAT (`[MEDIDO]`):** en [`INFORME_RESULTADOS.md`](file:///d:/qwen/AI-infra-study/INFORME_RESULTADOS.md) §14 y [`tanda2_h100/final.json`](file:///d:/qwen/AI-infra-study/artifacts/b3_1_klqat_prep/tanda2_h100/final.json), la destilación KL densa + CE desde `Qwen3.5-2B F16` en 1× H100 (`seq=2048`, `65.536 tok/paso`) sostuvo **`4.417–4.464 tok/s`** con **`26,8 GiB`** VRAM (`27,98M` tokens en `6.716,2 s` = `111,9 min`). En local (`GTX 1050 2 GB`), `Q4_K_M` (`1.211,9 MiB`) alcanzó **`36,21 tok/s`** (`pp512 = 732,3 tok/s`) y `Bonsai-2-2B PQ2_0` (`493,3 MiB`) llegó a **`70,10 tok/s`**.
- **`Qwen3.5-4B` KL-QAT y PTQ mixto (`[MEDIDO]`):** en [`klqat_tanda1/train_log.jsonl`](file:///d:/qwen/AI-infra-study/artifacts/b3_1_qwen35_4b_n3a1/klqat_tanda1/train_log.jsonl) y [`final.json`](file:///d:/qwen/AI-infra-study/artifacts/b3_1_qwen35_4b_n3a1/klqat_tanda1/final.json), el `4B` con `adamw8bit` y `--embd-mode scales` corrió en 1× H100 a **`~2.625 tok/s`** con **`57,74 GiB` asignados / `64,05 GiB` reservados** (`26,21M` tokens en `178,2 min`). En local (`GTX 1050`), [`b3_3_qwen35_4b_mix/README.md`](file:///d:/qwen/AI-infra-study/b3_3_qwen35_4b_mix/README.md) empaquetó `Exp 007` en **`1.447,70 MiB`** (`1.860 MiB` VRAM pico a `-c 2048` KV `f16`) a **`18,58 tok/s`** (`21,85 tok/s` con MTP `blk.32`).
- **`Qwen3-0.6B` en el ecosistema (`[MEDIDO]`):** según [`FACT-GAPS-REUSE.md`](file:///d:/qwen/topology-moe-gateway/docs/FACT-GAPS-REUSE.md) y [`TOOLKIT.md`](file:///d:/qwen/topology-moe-gateway/docs/TOOLKIT.md), `Qwen3-Embedding-0.6B` se probó en Workers AI y se revirtió por latencia (`p90 = 5,9 s` frente a `0,6 s` de `bge-m3`), mientras [`local-topology-moe/README.md`](file:///d:/qwen/topology-moe-gateway/docs/local-topology-moe/README.md) planteó `Qwen2.5-0.5B` o `Qwen3-0.6B` + 8 LoRAs como base local para GTX 1050 (plan sin ejecutar).

### 0.3 Contrato con `topology-moe-gateway`
En [`src/router.ts`](file:///d:/qwen/topology-moe-gateway/src/router.ts), [`src/engines/experts.ts`](file:///d:/qwen/topology-moe-gateway/src/engines/experts.ts), [`src/engines/adapters.ts`](file:///d:/qwen/topology-moe-gateway/src/engines/adapters.ts), [`src/engines/failover.ts`](file:///d:/qwen/topology-moe-gateway/src/engines/failover.ts) y [`serving/modal_vllm.py`](file:///d:/qwen/topology-moe-gateway/serving/modal_vllm.py):
- El gateway proyecta cada consulta sobre **8 nodos**: `CIENCIA`, `NUTRICION`, `DEPORTE`, `LONGEVIDAD`, `LEGAL`, `FINANZAS`, `CODIFICACION` y `ESCRITURA`.
- En turnos híbridos (`margin < 0,08`), `buildDomainLayer(top1, top2, true)` fusiona las capas de dominio y `adapterDomain()` busca un adaptador conjunto ordenado (`longevidad_nutricion`) antes de caer en `top1`.
- El motor `self_hosted` envía `model: "<adaptador>"` a vLLM en Modal (`SELF_HOSTED_SAFE_PROMPT_LIMIT = 6.656` sobre ventana `8.192`) con sondeo previo `/health` + SSE `waking_gpu` y failover transparente hacia Workers AI (`@cf/google/gemma-4-26b-a4b-it`) → Nebius (`DeepSeek-V4.1-Flash-1017` / `GLM-5.3-Flash` / `MiniMax-M3.1-Flash`) → Scaleway.

---

## 1. Selección de familias de estudiantes candidatos (Apache-2.0 / MIT estrictas)

Siguiendo la política de licencias de [`datasets_manifest.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/datasets_manifest.json) (solo **Apache-2.0 / MIT** para pesos publicables; quedan excluidos `Llama-3.2-1B/3B` por licencia Llama Community y `Qwen2.5-3B` / `Qwen2.5-Coder-3B` por licencia *Qwen Research*), evaluamos cuatro familias reales actuales (diciembre 2026) across `0.6B–1.7B`, `2B–3B` y `4B`:

### 1.1 Comparativa técnica de estudiantes candidatos

| Familia y modelo HF | Licencia | Params totales / activos texto | Arquitectura | Vocabulario | ¿Match `Qwen4`? | Peso BF16 / Q4_K_M | Soporte `vLLM` / `llama.cpp` | Español + Código (referencias públicas `[FUENTE EXTERNA]`) |
| :--- | :--- | :--- | :--- | ---: | :---: | :--- | :--- | :--- |
| **`Qwen/Qwen3.5-0.8B`** | Apache-2.0 | `0,87B` / `~0,75B` | Híbrida GDN+GQA (`18+6`, `H=1024`, `F=3584`) + Visión | **`248.320`** | **Sí (1:1)** | `1,63 GB` / `~0,51 GB` | Nativo `qwen3_5` (requiere vLLM reciente) / `llama.cpp` | MMLU-Pro `~29,7 %`; 201 idiomas; el `lm_head` (`254M` params) consume ~34 % del modelo texto. |
| **`Qwen/Qwen3.5-2B`** | Apache-2.0 | `2,30B` / **`1,88B`** (`[MEDIDO]` `n3a1_dims.json`) | Híbrida GDN+GQA (`18+6`, `H=2048`, `F=6144`) + Visión | **`248.320`** | **Sí (1:1)** | `3,52 GiB` texto (`[MEDIDO]`) / **`1,18 GiB`** (`[MEDIDO]`) | Nativo vLLM + `llama.cpp` (`36,2 tok/s` en 1050) | MMLU-Pro `~55,3 %`, GPQA-D `45,6 %`, LiveCodeBench v6 `20,2 %`; excelente balance español/edge. |
| **`Qwen/Qwen3.5-4B`** *(Recomendado)* | Apache-2.0 | `4,70B` / **`4,21B`** (`[MEDIDO]` `anatomy_qwen35_4b.json`) | Híbrida GDN+GQA (`24+8`, `H=2560`, `F=9216`) + Visión | **`248.320`** | **Sí (1:1)** | `7,84 GiB` texto (`[MEDIDO]`) / `~2,74 GB` (`1,45 GB` Exp007) | Nativo vLLM + `llama.cpp` (`Exp 007` probado) | MMLU-Pro `~79,1 %`, GPQA-D `~76,2 %`, LiveCodeBench v6 `~55,8 %`, IFEval `~89,8 %`; modo `<think>` nativo. |
| **`Qwen/Qwen3-1.7B`** / **`Qwen3-4B-Instruct-2507`** | Apache-2.0 | `1,72B` (`1,4B` no-emb) / `4,02B` | Transformer GQA denso puro (`28` / `36` capas, sin GDN ni visión) | `151.936` | **No** | `3,44 GB` / `1,28 GB` (`1.7B`) · `8,04 GB` / `2,50 GB` (`4B`) | **Maduro 100 %** (multi-LoRA sin quirks GDN ni LCM 544/1088) | `Qwen3-4B-2507`: MMLU-Pro `69,6 %`, GPQA `62,0 %`, LiveCodeBench `35,1 %`, IFEval `83,4 %`. Muy buen español. |
| **`google/gemma-4-E2B-it`** / **`E4B-it`** | Apache-2.0 | `5,1B` (`2,3B` ef.) / `8,0B` (`4,5B` ef.) | SWA+Global+KV compartido + **PLE en RAM** (`[MEDIDO]` en `b3_2`) | `262.144` | **No** | `8,64 GiB` / `3,12 GiB` (`E2B Q4_0`, `[MEDIDO]`) | Nativo vLLM (`vllm` Gemma 4) y `llama.cpp` | E2B: GPQA-D `43,4 %`, LCB `44,0 %`. E4B: GPQA-D `58,6 %`, LCB `52,0 %`. Penalización PLE en VRAM/RAM (`1,84 GiB` solo PLE en E2B). |
| **`mistralai/Ministral-3-3B-Instruct-2512`** | Apache-2.0 | `3,8B` (`3,4B` LM + `0,4B` Visión) | Transformer denso 256k + Visión | `131.072` | **No** | `~7,60 GB` / `~2,15 GB` | Nativo vLLM y `llama.cpp` | GPQA-D `53,4 %`, LCB `54,8 %`, AIME `72,1 %`. Excelente español/EU y tool-calling JSON; pero tokenizador distinto. |

> **Nota crítica de arquitectura en `Qwen3.5` (problema real verificado en vLLM):**
> 1. Al igual que ocurrió en `G-S0-sglang` con `Qwen4`, las capas `GatedDeltaNet` (`in_proj_qkv`, `in_proj_z`, `out_proj`) en `Qwen3.5` utilizan proyecciones empaquetadas (`in_proj_qkvz`) en vLLM; versiones antiguas de vLLM sufrían un bug en `expand_packed_lora()` cuando el adaptador omitía uno de los sub-módulos o no alineaba los nombres de `packed_modules_mapping` (GitHub `#47639`, `#49354`). **Mitigación obligatoria:** ejecutar una micro-sonda **`S0-B`** (`make_probe_lora.py` en `L4`, `< 0,25 USD`) verificando `base = zero != noise` en `attn + GDN + MLP` antes de entrenar.
> 2. Al igual que `Qwen4-35B-A3B`, `Qwen3.5-{0.8B, 2B, 4B}` incluye torre de visión (`~100–400M` params); en `serving` y `gen_eval` debe usarse `--limit-mm-per-prompt '{"image":0,"video":0}'` (o exportar `text_config`-only si el peso de visión ocupa VRAM útil).
> 3. El bloque LCM de KV en híbridos `3:1` GDN+GQA (`544` tokens en `0.8B/2B/4B` vs `1.088` en `Qwen4`) afecta al *prefix caching* en prefijos cortos; [`TOPOLOGICAL_RING`](file:///d:/qwen/topology-moe-gateway/src/router.ts) + memoria episódica suele superar o acercarse a ese umbral en conversaciones multi-turno, pero conviene medirlo igual en `S0-B`.

### 1.2 Análisis crítico del tokenizador (`Qwen4-35B-A3B` vs `Qwen3.5` vs `Qwen3` / `Gemma 4` / `Ministral 3`)

1. **Verificación directa en disco (`Qwen4` ≡ `Qwen3.5` a nivel de vocabulario BPE):**
   - [`models/qwen4_35b_meta/README-tokenizer.md`](file:///d:/qwen/AI-infra-study/b3_4_qwen4_9b_surgery/models/qwen4_35b_meta/README-tokenizer.md#L8-L10) establece: *"Qwen4 uses the same BPE vocabulary as the Qwen3.5 series."*
   - [`models/qwen4_35b_meta/config.json`](file:///d:/qwen/AI-infra-study/b3_4_qwen4_9b_surgery/models/qwen4_35b_meta/config.json#L123) y [`models/qwen4_35b_meta/tokenizer_config.json`](file:///d:/qwen/AI-infra-study/b3_4_qwen4_9b_surgery/models/qwen4_35b_meta/tokenizer_config.json#L3-L268) fijan `vocab_size = 248320` (`248.044` tokens base + `276` slots especiales), idénticos byte a byte a los de `Qwen3.5-2B` y `Qwen3.5-4B` registrados en [`n3a1_dims.json`](file:///d:/qwen/AI-infra-study/b3_1_hadamard_bonsai/n3a1_dims.json#L50-L108) y [`qwen35_special_tokens.json`](file:///d:/qwen/AI-infra-study/b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b/qwen35_special_tokens.json#L1-L11): `248044` (`<|endoftext|>`), `248045` (`<|im_start|>`), `248046` (`<|im_end|>`), `248068` (`<think>`), `248069` (`</think>`).
   - **Matiz de ingeniería detectado entre plantillas de chat (`encoding_qwen4.py` vs `qwen35_chat_template.jinja`):** aunque el diccionario `ID ↔ bytes` es idéntico, `Qwen4ChatEncoder` antepone `"Reasoning effort is set to high."` en el turno `system` y tokeniza `<think>` dentro de mensajes de usuario como texto plano (`361, 26003, 29`), mientras que [`qwen35_chat_template.jinja`](file:///d:/qwen/AI-infra-study/b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b/qwen35_chat_template.jinja#L147-L154) usa `<|im_start|>assistant\n<think>\n` o `<think>\n\n</think>\n\n`. **Solución exacta:** al extraer logits Top-64 del `35B`, la caché se indexa **sobre los tokens de la respuesta del asistente** (idénticos token a token entre `35B` y `Qwen3.5`) mientras el prefijo de usuario/sistema se formatea con la plantilla nativa de cada modelo y se enmascara en la loss (`labels = -100`). Así la **destilación KL token-a-token es 100 % exacta**.

2. **Qué pasa cuando el tokenizador NO coincide (`Qwen3` `151.936`, `Gemma 4` `262.144`, `Ministral 3` `131.072`):**
   - **Opción 1 (Destilación a nivel de secuencia / SFT sobre respuestas + `<think>` del 35B):** coste cero de alineación de logits; compatible con cualquier familia (e.g. `Qwen3-4B` o `Ministral-3-3B`). Pierde la señal *dark knowledge* (probabilidades de los tokens no elegidos y calibración de incertidumbre del 35B), lo que suele penalizar más en tareas de elección múltiple calibrada (`FinQA`, `HEAD-QA`) que en formato/sintaxis (`HumanEval`).
   - **Opción 2 (Mapeo de vocabulario / ULD / DSKD por programación dinámica):** alinear sub-palabras BPE distintas (e.g. `248k` → `152k`) añade pérdida de alineación en tokens multipalabra en español/código y sobrecarga de cómputo en entrenamiento; con `30 USD/mes` no compensa frente a elegir `Qwen3.5` que ya tiene match exacto.
   - **Opción 3 (Profesor alternativo compatible en vocabulario):** usar `Qwen3-30B-A3B` (`151.936` vocab, aunque retirado de Workers AI el 2026-11-20) o `gemma-4-26b-a4b-it` (`262.144` vocab, usado ya en `topology-moe-gateway`). El problema metodológico es grave: ya no evalúas destilación desde **`Qwen4-35B-A3B`**, rompiendo la comparativa directa `35B → 20B/9B` vs `35B → micro-LLM`.

---

## 2. Dos arquitecturas de micro-LLMs para los 8 dominios de `topology-moe-gateway`

### 2.1 Arquitectura B1: 1 micro-base (`Qwen3.5-4B` o `2B`) + 8 LoRAs destilados en 1× L4 (`24 GB`)
- **Integración exacta con el gateway:** reutiliza literalmente [`serving/modal_vllm.py`](file:///d:/qwen/topology-moe-gateway/serving/modal_vllm.py) y [`src/engines/adapters.ts`](file:///d:/qwen/topology-moe-gateway/src/engines/adapters.ts) (`expertFor`), cambiando únicamente `GPU = "L4"` en [`serving/_common.py`](file:///d:/qwen/topology-moe-gateway/serving/_common.py) y apuntando `MODEL_DIR` al estudiante `Qwen3.5-4B` (o `2B`) con `--max-loras 8`.
- **Huella de LoRA (verificada por aritmética exacta de capas):**
  - En `Qwen4-20B K=144` (`40 × 144 × 3` matrices de expertos), **un solo LoRA `r=16` solo de expertos pesa `1.350 MiB` (`1,32 GiB`)**, es decir **`10,80 GB` los 8 LoRAs**; por eso en `s0_probe_vllm.json` un único LoRA `r=8` en el `9B` (`K=48`) ya consumió `2,29 GiB` de KV libre (`27,28 → 24,99 GiB`), y `serving/modal_vllm.py` tuvo que capar `--max-loras 4` (provocando thrashing de caché si alternan >4 dominios).
  - En **`Qwen3.5-4B`** (`attn + GDN + MLP`, `r=16` son `30,47M` params = `58,1 MiB`; `r=32` son `60,95M` params = `116,2 MiB`), **los 8 LoRAs `r=32` juntos pesan `930 MiB` (`0,91 GiB`)**. En **`Qwen3.5-2B`**, los 8 LoRAs `r=32` pesan **`477 MiB` (`0,47 GiB`)**. Todos caben residentes a la vez (`--max-loras 8`), con **cero swaps y cero cold starts al cambiar de dominio**.
- **Capacidad de VRAM en 1× L4 (`24 GB = 22,35 GiB` usable con `gpu_mem_util=0,90` → `20,1 GiB`):**
  - `Qwen3.5-4B FP8`: `~4,55 GiB` pesos + `0,91 GiB` (8 LoRAs `r=32`) + `~1,0 GiB` buffers/CUDA graph → **`~13,6–14,5 GiB` KV-cache libre** (`~435k–464k` tokens de contexto concurrente a `32 KiB/tok` FP16!).
  - `Qwen3.5-4B BF16`: `~8,42 GiB` texto (o `~9,3 GiB` con visión) + `0,91 GiB` LoRAs → **`~9,5–10,5 GiB` KV-cache libre** (`~300k+` tokens).
  - `Qwen3.5-2B FP8`: `~2,15 GiB` pesos + `0,47 GiB` LoRAs → **`~17,5 GiB` KV-cache libre** (`~1,45M` tokens a `12 KiB/tok` FP16!).
- **Horas en Modal:** a `0,74 USD/h` (`L4`), `30 USD/mes` compran **`40,54 h/mes`** (frente a `15,08 h/mes` en `L40S` a `1,99 USD/h`), y los `8 USD/mes` de demo rinden **`10,81 h/mes`** (`2,69×` más tiempo de servicio).

### 2.2 Arquitectura B2: 8 micro-LLMs independientes o 3 clústeres fusionados (`B2-8` y `B2-3`)
En `B2`, cada modelo se entrena por **full fine-tuning (FFT)** o **LoRA fusionado en pesos** (y se exporta a `Q4_K_M` / `FP8`), eliminando el overhead de adaptadores en inferencia y permitiendo especialización profunda en las capas iniciales y embeddings.

1. **Variante `B2-8` (8 modelos independientes de `0.8B` o `2B`):**
   - **En 1× L4 (`24 GB`) en Modal:** vLLM instancia un motor por modelo base, por lo que mantener 8 modelos residentes exige 8 procesos separados (`CUDA MPS`) o swap en disco. Con `Qwen3.5-2B FP8` (`~2,15 GB` × 8 = `17,2 GB` + `8 × ~0,8 GB` contextos CUDA/GDN = `~23,6 GB`), **no cabe con KV utilizable en 24 GB**; en `Q4_K_M` bajo `llama-server` (`1,18 GiB` × 8 = **`9,45 GiB`** pesos), sí cabrían los 8 en 24 GB, pero sin *continuous batching* de vLLM. Con `Qwen3.5-0.8B FP8` (`0,85 GB` × 8 = `6,8 GB` + `~4,8 GB` runtimes), caben los 8 en L4 dejando `~1,5 GB` KV por modelo.
   - **Trampa del *cold start* en Modal si se despliegan como 8 endpoints separados:** con `scaledown_window = 90 s`, una ráfaga que toque los 8 dominios despierta 8 contenedores (`8 × (~22 s load + 90 s idle) = ~15 min = 0,184 USD`), frente a **`0,023–0,026 USD`** de B1 compartido (**`~7×` más caro en tráfico disperso**).
   - **Dónde brilla `B2-8` — Local / Edge (`GTX 1050 2 GB`, CPU `16 GB`, Android Termux):**
     - `Qwen3.5-0.8B Q4_K_M`: `~0,51 GB` c/u (`~4,1 GB` los 8 en disco), cabe con margen `< 1 GB` en GTX 1050 o móvil.
     - `Qwen3.5-2B Q4_K_M`: `1,18 GiB` c/u (`[MEDIDO]` `1.211,9 MiB` en `b3_1`, **`36,21 tok/s`** en GTX 1050, `1.899 MiB` VRAM pico), total `~9,45 GiB` en disco los 8.
     - `Qwen3.5-4B`: `Q4_K_M` estándar pesa `~2,74 GB` (`21,9 GB` los 8; no cabe en GTX 1050 2 GB pero sí en portátiles 4–6 GB o 16 GB RAM CPU), o **`1,45 GB`** por modelo con la receta `Exp 007` (`[MEDIDO]` en `b3_3`, `18,58 tok/s` / `21,85 tok/s` MTP en GTX 1050).

2. **Variante `B2-3` (3 clústeres funcionales fusionados en `Qwen3.5-2B` o `4B`):**
   Agrupa los 8 dominios por afinidad léxica y fronteras híbridas reales de [`TOPOLOGICAL_RING`](file:///d:/qwen/topology-moe-gateway/src/router.ts#L30-L63):
   - **Clúster 1 — `BioTriad` (`NUTRICION + DEPORTE + LONGEVIDAD`):** comparte bioquímica metabólica, fisiología y evidencia clínica (`headqa_es`, `medmcqa`).
   - **Clúster 2 — `STEM/Code` (`CODIFICACION + CIENCIA`):** comparte código, algoritmos, física/química y trazas `<think>` (`humaneval`, `mbpp`, `OpenR1-Math`, `OpenCodeReasoning`).
   - **Clúster 3 — `Biz/Prose` (`FINANZAS + LEGAL + ESCRITURA`):** comparte razonamiento numérico corporativo, derecho español/UE y redacción estructurada (`finqa`, `mmlu_prox_es`, `escritura`).
   - **Densidad en 1× L4 (`24 GB`):** 3 instancias de `Qwen3.5-2B FP8` suman `~6,45 GiB` en pesos + `~2,5 GiB` runtime = `~9,0 GiB`, dejando **`~13–15 GiB` libres de KV** (`~4,5 GiB`/clúster) en **una sola L4**, eliminando 5 contenedores extra y cubriendo turnos híbridos intra-clúster (como `longevidad_nutricion`) sin conmutación de pesos.

### 2.3 Tabla comparativa cuantitativa: B1 vs B2 vs Opción A (`Qwen4-20B-A3B`)

*(Metodología de velocidades `tok/s`: valores de `Qwen4-9B`, `Qwen4-20B` batch, `2B Q4_K_M` y `4B Exp007` son **`[MEDIDO]`**; los valores `bs=1` y batch en L4 se calculan por roofline de ancho de banda `300 GB/s` con factor de eficiencia `~75 %` calibrado contra `Qwen4-9B BF16` medido en L40S [`70,6–85,2 tok/s` a `864 GB/s`]).*

| Dimensión | **Opción A (`20B K=144` + 8 LoRAs)** | **B1-4B (`Qwen3.5-4B` + 8 LoRAs)** | **B1-2B (`Qwen3.5-2B` + 8 LoRAs)** | **B2-3 (`3× Qwen3.5-2B` clústeres)** | **B2-8 (`8× 2B` endpoints / edge)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPU Modal mínima** | **L40S (`48 GB`, `1,99 USD/h`)** | **L4 (`24 GB`, `0,74 USD/h`)** | **L4 (`24 GB`, `0,74 USD/h`)** | **L4 (`24 GB`, `0,74 USD/h`)** | L4 (1×/endpoint, o swap local) |
| **VRAM pesos (FP8 + LoRAs)** | `~21,9 GiB` base `[MEDIDO]` + hasta `~6–10 GiB` LoRAs (`max_loras=4`) | `4,55 GiB` + **`0,91 GiB`** (8 LoRAs `r=32`) | `2,15 GiB` + **`0,47 GiB`** (8 LoRAs `r=32`) | `~6,45 GiB` (3 bases FP8, 0 LoRAs) | `2,15 GiB`/cont (`17,2 GiB` si co-res.) |
| **KV-cache libre en Modal** | `16,82 GiB` sin LoRA `[MEDIDO]`; `~10–12 GiB` con LoRA `[EST.]` | **`~14,5 GiB`** (`~450k` tok FP16) `[EST.]` | **`~17,5 GiB`** (`~1,45M` tok FP16) `[EST.]` | **`~13,0 GiB`** (`~4,3 GiB`/clúster) `[EST.]` | `~18,0 GiB`/cont (OOM si 8× en 1 L4 FP8) |
| **`tok/s` single (`bs=1`) Modal** | `~70–90 tok/s` (L40S) `[EST.]` | `~45–55 tok/s` (L4 FP8) / `~27` BF16 `[EST.]` | **`~100–120 tok/s`** (L4 FP8) `[EST.]` | **`~100–120 tok/s`** (L4 FP8) `[EST.]` | `~100–120 tok/s` (L4 FP8) `[EST.]` |
| **`tok/s` batched Modal** | **`1.064 tok/s`** (`[MEDIDO]` `gen_1b`) | `~420–480 tok/s` (L4) `[EST.]` | `~800–900 tok/s` (L4) `[EST.]` | `~650–750 tok/s` (L4) `[EST.]` | `~800–900 tok/s` (L4) `[EST.]` |
| **`USD / 1M` tok salida (bs=1 / batch)** | `6,91` / **`0,52 USD`** | `3,88` / **`0,46 USD`** | **`1,79` / `0,24 USD`** | `1,79` / `0,29 USD` | `1,79` / `0,24 USD` |
| **Horas activas con `8 USD/mes` demo** | `4,02 h` | **`10,81 h` (`2,69×`)** | **`10,81 h` (`2,69×`)** | **`10,81 h` (`2,69×`)** | `10,81 h` globales (repartidas en 8) |
| **Coste por *cold wake* (+90s idle)** | `0,169 USD` (`215s` load → **`~47` wakes/`8 USD`**) | **`0,026 USD`** (`~35s` load → **`~308` wakes**) | **`0,023 USD`** (`~22s` load → **`~348` wakes**) | `0,027 USD` (`~40s` load → `~296` wakes) | `0,023 USD` (1) · **`0,184 USD` (8× ráfaga)** |
| **Peso Q4_K_M / Local `GTX 1050 2GB`** | `~11–13 GB` → **Inviable en 1050** (`~3–5 tok/s` CPU) | `~2,74 GB` Q4_K_M (4GB GPU/CPU) · **`1,45 GiB` Exp007 (`18,6–21,9 tok/s` `[MEDIDO]`)** | **`1,18 GiB`** (`36,2 tok/s` `[MEDIDO]`, `1,9 GiB` pico) | `3,54 GiB` disco los 3 (`1,18 GiB` activo a `36,2 tok/s`) | `9,45 GiB` disco los 8 (`1,18 GiB` activo; `4,1 GB` si `0.8B`) |

---

## 3. Receta de destilación realista para `30 USD/mes` en Modal (piloto de 2 dominios)

### 3.1 Selección crítica de los 2 dominios piloto (hallazgo sobre `gen_pack.jsonl`)

Al inspeccionar la distribución exacta por `(dominio, suite)` de [`gen_pack.jsonl`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/data/gen_pack.jsonl) (`2.195` ítems), aparece un hecho decisivo que no se veía a simple vista en `score_gen_1b.json`:

| Dominio | Suites incluidas en `gen_pack.jsonl` | Ítems objetivos (sin juez LLM) | Ítems `benchmark_v2` / `escritura` (con juez) | Total ítems | Observación para piloto |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`CODIFICACION`** | `humaneval` (164) + `mbpp` (257) + `mmlu_prox_es` (23) + `benchmark_v2` (28) | **444** | 28 | **472** | **`1b` sacó `0,00 %` en HumanEval/MBPP.** Piloto obligatorio nº 1. |
| **`FINANZAS`** | `finqa` (300) + `mmlu_prox_es` (107) + `benchmark_v2` (27) | **407** | 27 | **434** | **`1b` cayó `-18,00 pp` en FinQA (`46,67 → 28,67 %`).** Máxima potencia estadística objetiva. |
| **`LONGEVIDAD`** | `headqa_es` (272) + `medmcqa` (400) + `mmlu_prox_es` (43) + `benchmark_v2` (28) | **715** | 28 | **743** | **`1b` cayó `-9,50 pp` en `headqa_es` (`83,25 → 73,75 %`).** Cubre biomedicina/salud ES+EN. |
| **`CIENCIA`** | `headqa_es` (128) + `mmlu_prox_es` (176) + `benchmark_v2` (27) | **304** | 27 | **331** | `1b` cayó `-6,14 pp`. |
| **`LEGAL`** | `mmlu_prox_es` (51) + `benchmark_v2` (30) | 51 | 30 | 81 | LegalBench sigue vacío en `gen_pack`. |
| **`NUTRICION`** | `benchmark_v2` (28) | **0** | **28** | **28** | **Trampa metodológica:** 0 ítems objetivos y `n=28` (SE `~9,4 pp`); depende 100 % del juez. |
| **`DEPORTE`** | `benchmark_v2` (29) | **0** | **29** | **29** | Igual que `NUTRICION`: 0 ítems objetivos. |
| **`ESCRITURA`** | `escritura` (48: 24 ES + 24 EN) + `benchmark_v2` (29) | 0 (solo auto) | 77 | 77 | Juez ciego pareado `gpt-oss-120b` + `distinct-n`. |

**Recomendación de piloto de 2 dominios:**
1. **Piloto 1: `CODIFICACION`** (`444` ítems objetivos, `1b` = `0 %` en código).
2. **Piloto 2: `FINANZAS`** (`407` ítems objetivos, `-18 pp` en `FinQA`, requiere precisión numérica + español societario) **o bien `SALUD/BioTriad`** evaluado sobre **`LONGEVIDAD` (`715` ítems médicos ES/EN) + `NUTRICION` (`28` ítems `benchmark_v2` puntuados con `@cf/openai/gpt-oss-120b` en Workers AI gratuito)**. Usar `NUTRICION` aislado (`n=28`) haría imposible pasar ningún gate estadístico con IC95 estrecho.

### 3.2 Las 3 técnicas de destilación evaluadas por relación calidad / dólar

Todas usan exclusivamente datasets permisivos de [`datasets_manifest.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/datasets_manifest.json) (Apache-2.0, MIT, CC-BY-4.0, ODC-By; sin CC-BY-SA ni NC; tope ≤ 3 épocas en datos propios ES) y filtrados con las ventanas de 32 palabras/tokens de [`synth_qa.py`](file:///d:/qwen/AI-infra-study/infra/modal-train/synth_qa.py).

#### a) Destilación a nivel de secuencia offline (Zero-KL online — base más robusta calidad/$)
- **Generación con el `35B` en H200 FP8:** en `gen_eval_0_synth`, `Qwen4-35B-A3B` generó `2.195` ítems + sintetizó `1.159` pares QA+`<think>` desde `718` docs en una sola sesión de **`1,45 USD`** reales (`~14–17 min` en H200 a `4,99 USD/h`).
  - Para **2 dominios piloto** (`~1.000` docs/dominio → `~1.600–2.000` pares limpios ≈ `1,0–1,5M` tokens/dominio de respuestas+`<think>` del 35B, combinados con `OpenCodeReasoning` / `OpenThoughts3` para código y `medical-o1-reasoning-SFT` / `MedExpQA` / `financial-reports-sec` QA para salud/finanzas): **`~0,95 USD`** en H200 (`~11,5 min` incl. arranque).
  - Para los **8 dominios** (`~6.000` docs → `~10.000` pares + datasets públicos curados = `1,5–2,0M` tokens/dominio): **`~3,00 USD`** en H200 (`~36 min`).
- **Entrenamiento del estudiante (`Qwen3.5-4B` o `2B`, LoRA `r=32`, BF16 sin teacher en GPU):**
  - Referencia medida: `Qwen3.5-4B` KL-QAT con profesor 4B en memoria y optimizador de pesos completos sostuvo `2.625 tok/s` en H100 (`57,7 GiB`). Con **solo LoRA `r=32` (`60,9M` params entrenables, `~12–16 GiB` VRAM BF16)** y sin profesor en VRAM, `L40S` (`1,99 USD/h`, 366 TFLOP/s BF16) alcanza `~3.800–5.000 tok/s` (`[EST.]`) y `H100` (`4,29 USD/h`, 756–989 TFLOP/s) alcanza `~8.500–12.000 tok/s`.
  - Para **`4M` tokens por dominio** (`2M` tokens × 2 épocas): en `L40S` tarda **`~13–17 min` + `2 min` carga = `~16,5 min` = `0,55 USD/dominio`** (`~1,10 USD` los 2 pilotos; `~4,40 USD` los 8 dominios). En `Qwen3.5-2B` cuesta aún menos (`~0,30–0,38 USD/dominio`).

#### b) Logit-KL offline (Top-64 cacheados del `35B`) — **viabilidad exclusiva `Qwen3.5`**
- **Almacenamiento exacto en Modal Volume (calibrado contra `logits_top64_35b.npz`):**
  - [`logits_top64_35b.npz`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/.tmp/logits_top64_35b.npz) guarda `values: float16` (`2 B`) + `indices: int32` (`4 B`) para Top-64 = **`384 bytes/token`** sin comprimir (`366,2 MiB` por `1M` tokens de asistente).
  - En `SFT` con loss enmascarada en el prompt, los tokens de asistente suelen ser el `50–65 %` de los `2M` tokens/dominio (`~1,1M` tokens efectivos): **`~422 MB/dominio`** (`~240 MB` si se comprime `zstd` o `K=32`).
  - Los **2 pilotos (`~2,2M` tok asistente)** ocupan **`~0,84 GB`**; los **8 dominios (`~8,8M` tok)** ocupan **`~3,38 GB`** (`< 0,50 USD/mes` de almacenamiento en Volume).
- **Coste de extracción en H200 (prefill puro sobre secuencias ya curadas):**
  - Con `vLLM` (`--max-logprobs 64`, `max_tokens=1`, `prompt_logprobs=64`) o forward PyTorch FP8 en bloques sobre H200, la velocidad de prefill de un `3B` activo supera los `10.000–20.000 tok/s`. Procesar `2M` tokens brutos por piloto (`4M` totales) toma `~3,3 min` de cómputo + `3,2 min` carga = **`6,5 min = ~0,55 USD`**; para los 8 dominios (`16M` tokens brutos) son `~19 min = ~1,60 USD`.
- **Coste de entrenamiento y ganancia esperada frente a (a):**
  - En `L40S`, calcular `chunked_logsumexp` sobre `248.320` logits del estudiante + gather Top-64 + KL con cola residual añade `~25–30 %` de tiempo frente a SFT puro: `~0,70–0,75 USD/dominio` (`~1,40 USD` 2 pilotos; `~6,00 USD` 8 dominios).
  - **Ganancia esperada (`[EST.]`):** `+1 a +3 pp` en benchmarks de elección múltiple/numérica calibrada (`FinQA`, `HEAD-QA`, `MMLU-ProX`) y menor deriva de estilo respecto al `35B`, con mayor impacto cuando el dominio tiene poca muestra propia.

#### c) On-policy / GKD / Reverse-KL ligero — **descartado para el piloto de `30 USD/mes`**
- **Por qué no cabe online:** mantener `Qwen4-35B-A3B` (`~70 GB` BF16 o `~35 GB` FP8 + `41 GB` PLE) y `Qwen3.5-4B` entrenando a la vez excede `H100 80 GB`, exigiendo **H200 (`4,99 USD/h`)** con generación autoregresiva del estudiante en cada paso (`~400–900 tok/s` netos). `4M` tokens por dominio costarían `~75–165 min` = **`6,20–13,70 USD/dominio`** (`50–110 USD` para 8 dominios → rompe el crédito Starter).
- **Alternativa pragmática si (b) se estanca:** un *pseudo-on-policy* en **1 ronda batch** (`rollout` de ~500 prompts fallidos en `L40S` + re-etiquetado/Top-64 del `35B` en `H200` + 1 época extra) cuesta **`~1,20–1,50 USD`** en los 2 pilotos.

### 3.3 Presupuesto exacto en Modal (pilotos y escalado a 8 dominios)

Todas las cifras replican las tarifas de [`modal_budget.py`](file:///d:/qwen/AI-infra-study/infra/modal-train/modal_budget.py) (`L4 = 0,74`, `L40S = 1,99`, `H100 = 4,29`, `H200 = 4,99 USD/h`) y los tiempos reales de carga/generación medidos en `ledger.jsonl`:

| Fase / Escenario | Desglose de jobs Modal | Coste estimado | ¿Cabe en 1 mes Starter (`28 USD` cap)? |
| :--- | :--- | ---: | :---: |
| **Experimento 1: Piloto mínimo 2 dominios (Sequence-SFT en `Qwen3.5-4B`)** | `S0-B` probe (`L4`, `0,25`) + `gen_eval` virgen (`L40S`, `0,45`) + `H200 synth_qa` 2 dom (`0,95`) + entreno 2 LoRAs SFT (`L40S`, `1,10`) + `gen_eval` 2 dom (`L40S`, `0,45`) + buffer 20 % (`0,64`) | **`3,84 USD`** | **Sí (13,7 % del tope)** |
| **Experimento 1 + 2: Piloto completo (`+ Top-64 KL` + ablación `Qwen3.5-2B`)** | Exp. 1 (`3,84`) + `H200` caché Top-64 2 dom (`0,55`) + entreno 2 LoRAs KL (`1,40`) + eval KL `4B` y `2B` (`0,70`) + entreno `2B` KL (`0,75`) | **`7,24 USD`** | **Sí (25,9 % del tope)** |
| **Escalado 8 dominios B1 (`Qwen3.5-4B` + 8 LoRAs, SFT + Top-64 KL)** | `S0-B` (`0,25`) + virgen (`0,45`) + `H200 synth_qa` 8 dom (`3,00`) + `H200 Top-64` 8 dom (`1,60`) + entreno 8 LoRAs KL (`6,00`) + `gen_eval` 8 dominios (`2,20`) + buffer 15 % (`2,03`) | **`15,53 USD`** | **Sí (55,5 % del tope; deja `~12,5 USD` para demo)** |
| *(Referencia)* **Opción A completa (`PLAN.md` §5, Meses 1–4)** | `1c` + `Paso 2` + `0+` + `3A` + `3B` + evals (4 meses de crédito Starter) | **`~100,50 USD`** | Requiere **4–5 meses** |

> **Nota sobre optimización de `gen_eval` en los 8 dominios:** como un LoRA `d` solo evalúa los ítems de su dominio `d` (e.g., `472` de `CODIFICACION` o `434` de `FINANZAS`) más una muestra cruzada de control de regresión, un único contenedor `vLLM` en L40S con `--enable-lora --max-loras 8` puede evaluar los 8 adaptadores en **una sola carga de motor** (`~215 s` evitados × 7 = `~25 min` de L40S ahorrados → `~0,85–1,20 USD` de eval total, o `~2,20 USD` evaluando incluso el paquete completo).

---

## 4. Protocolo de comparación justa («Poda MoE vs. Destilación Micro-LLM»)

Para producir una tabla publicable en `ablation_ladder.json` sin contaminar la rama de Opción A ni modificar [`b3_5_qwen4_ladder/gates.json`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/gates.json) ahora mismo:

### 4.1 Conexión al mismo harness (`gen_pack.jsonl` + `score_gen.py`)
1. **Paquete y muestreo idénticos:** ejecutar [`gen_eval.py`](file:///d:/qwen/AI-infra-study/infra/modal-train/gen_eval.py) sobre el **mismo `gen_pack.jsonl` (`2.195` ítems, `sha256: b3aa135c...`)** y `gen_pack_header.json` (`temperature=0.0` greedy en MC/numeric/code/open; `0.7 / top_p=0.95` en `ESCRITURA`; `enable_thinking=False` en la fila principal).
   - **Ablación secundaria separada (`thinking=True`):** dado que `Qwen3.5-4B` destaca precisamente con `<think>` (`GPQA 76,2 %`), se puede medir una fila auxiliar etiquetada explícitamente como `B-distill-think` (no mezclada en el carril `non-thinking` de `0`/`1b`/`2`).
2. **Mismo motor y cuantización (`vLLM` FP8 en L40S para el carril generativo):** para cumplir la invariante de [`ladder/ladder.py`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/ladder/ladder.py#L34-L37) (`mismo motor y cuantización en todos los peldaños`), la evaluación oficial del carril generativo corre en **`vLLM` `--quantization fp8` en L40S** (con `--limit-mm-per-prompt '{"image":0,"video":0}'`), registrando además una métrica de **paridad L4 vs L40S** y **Delta BF16 vs FP8** (para verificar que FP8 no penaliza un 4B denso) más la columna **Delta Q4 (`Q4_K_M` en `llama.cpp`)**.
3. **Mismo scorer (`score_gen.py`) y estadística pareada:** pasar las salidas JSONL por [`score_gen.py`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/scripts/score_gen.py) (`--compare-to gen_0.jsonl` y `--compare-to gen_2.jsonl`) con McNemar exacto y bootstrap pareado estratificado (10.000 remuestreos, IC95), completando el juez ciego `@cf/openai/gpt-oss-120b` de [`ESCRITURA_PROTOCOL.md`](file:///d:/qwen/AI-infra-study/b3_5_qwen4_ladder/eval/ESCRITURA_PROTOCOL.md) para `benchmark_v2` y `escritura`.

### 4.2 Escalera comparativa unificada (5+ peldaños obligatorios)

| Peldaño | Modelo | Rol científico en la comparativa | Qué mide exactamente |
| :--- | :--- | :--- | :--- |
| **`0` (`teacher`)** | `Qwen4-35B-A3B` FP8 | Techo absoluto (`68,65 %` `macro_qa` `[MEDIDO]`) | Límite superior del sistema. |
| **`1b` / `1c` / `2`** | `Qwen4-20B-A3B K=144` (+ LoRA_d) | Candidato Opción A (`1b` = `34,32 %` `[MEDIDO]`; `1c`/`2` pendientes) | Cuánto retiene la poda MoE al 56 % de expertos. |
| **`b3_4` (`control`)** | `Qwen4-9B-A3B K=48` (+ LoRA_d) | Control MoE ultra-podado (`GPQA 28,28 %` `[MEDIDO]`) | Si podar a 9B colapsa el razonamiento más que destilar un 4B. |
| **`B-virgin` *(control obligatorio)*** | `Qwen3.5-4B` (y `2B`) **base sin destilar** | **Línea base virgen del estudiante** | Aísla cuánto aporta el estudiante Apache-2.0 *out-of-the-box* antes de gastar 1 USD en el 35B. |
| **`B-distill`** | `Qwen3.5-4B` (y `2B`) **destilado del 35B** (B1 LoRA / B2 merged) | **Candidato Opción B** | Ganancia pura de destilación (`B-distill - B-virgin`) y paridad vs Opción A (`B-distill` vs `2`). |

*(Además de las métricas de calidad `macro_qa_d`, `distinct-n` y `loops`, la tabla debe reportar 4 ejes de eficiencia: **VRAM total GiB**, **KV libre GiB**, **tok/s (`bs=1` y `batch`)** y **calidad por dólar/GB** `macro_qa / (USD/1M tok)` y `macro_qa / GiB_VRAM`).*

### 4.3 Gates preregistrados propuestos `G-B-pilot` (borrador textual; sin editar `gates.json`)

Si se decide lanzar Opción B, estos 4 gates deberían congelarse en commit antes de medir:

- **`G-B-S0` (Infraestructura y LoRA en `Qwen3.5`, L4 `0,25 USD`):**
  - `probe.vllm.qwen35.attn.applied == 1` y `probe.vllm.qwen35.gdn.applied == 1` y `probe.vllm.qwen35.mlp.applied == 1` (`base = zero != noise` con `make_probe_lora.py`).
  - `vram.vllm.l4.kv_free_gb >= 10,0 GiB` con `--max-loras 8` y `--quantization fp8` (o `bf16`).
  - *Si falla GDN en LoRA vLLM:* probar `--dtype bfloat16` o actualización de imagen vLLM; si persiste, restringir LoRA a `attn + mlp` (validando paridad HF vs vLLM) o usar `B2-3` fusionado.
- **`G-B-distill` (Aporte real de la destilación del 35B frente al estudiante virgen):**
  - En ambos dominios piloto (`CODIFICACION` y `FINANZAS` / `SALUD`), la estimación puntual `macro_qa_d.delta.(B_distill - B_virgin) >= 0,0`, y en al menos un piloto el límite inferior del IC95 pareado cumple **`macro_qa_d.ci95_low.(B_distill - B_virgin) > 0,0`**, con `loops <= loops(B_virgin)` y sin regresión de `distinct_2` > 5 %.
  - *Lectura:* si `B-virgin` ya empata o gana a `B-distill`, la destilación no aporta valor y basta servir `B-virgin` o prompts del router.
- **`G-B-vs-A` (Decisión de arquitectura para `topology-moe-gateway` y CV):**
  - **Reemplazar Opción A en L4 (`replace_opt_a`):** si en los pilotos `retention_macro_qa_d.(B_distill / 2) >= 0,95` (o `ci95_low >= -2,0 pp`) **Y** `vram_total_l4_gb <= 12` **Y** coste por despertar frío ≤ `0,25×` de L40S.
  - **Complemento híbrido por dominio/tier (`hybrid_complement`):** si `B-distill` cumple `>= 0,95` en `CODIFICACION` / sintaxis / tier `s` (L4 y edge GTX 1050) pero el `20B` (o `35B`) mantiene ventaja `>= +5,0 pp` en dominios de conocimiento largo (`FINANZAS` / `LONGEVIDAD` / `CIENCIA`). Se integra en [`signal-decision.ts`](file:///d:/qwen/topology-moe-gateway/src/routing/signal-decision.ts): `topological-moe-auto` despacha a `L4 (B1)` las consultas de baja/media complejidad y escala a `20B/35B/DeepSeek` solo las de alta complejidad factual.
  - **Cierre negativo documentado (`close_opt_b`):** si `B-distill` queda `< 85 %` de `20B + LoRA_d` y `< +2 pp` sobre `B-virgin`.
- **`G-B-edge` (Paridad Q4 local en `GTX 1050 2 GB`):**
  - Para `B-distill` en `2B Q4_K_M` (o `4B Exp 007`): `|PPL_Q4 - PPL_BF16| / PPL_BF16 <= 0,08`, `tg128 >= 18,0 tok/s` y `VRAM_pico <= 1.900 MiB` a `-c 2048`.

---

## 5. Riesgos, trampas y veredicto honesto (Producto + CV)

### 5.1 Dónde ganan y dónde pierden los micro-LLMs destilados frente al `20B K=144` podado

| Eje | Dónde gana **Opción B (`Qwen3.5-4B / 2B` destilado)** | Dónde pierde frente a **Opción A (`Qwen4-20B K=144`)** |
| :--- | :--- | :--- |
| **Código limpio de serie** | En `Qwen3.5-4B`, el modelo parte de sintaxis Python sana (`LiveCodeBench ~55,8 %` virgen) en vez de reconstruir un modelo MoE con **`0,00 %`** en `HumanEval`/`MBPP` tras podar 112 expertos (`1b`). | Si se activa en modo no-thinking para igualar latencia extrema en problemas algorítmicos raros, pierde frente a un `20B/35B` bien curado con trazas largas. |
| **Economía Modal y demo** | Cabe entero en **1× L4 (`0,74 USD/h`)** con `14,5 GiB` KV y `~0,026 USD` por despertar frío (`~308` wakes/`8 USD`). Entrenar los 8 dominios cuesta `~15,5 USD` (vs `>100 USD`). | Si la demo tiene alta concurrencia sostenida (`batch=32+`), la L40S del `20B` iguala el `USD/1M tok` (`0,52` vs `0,46 USD`) gracias a sus `864 GB/s` de ancho de banda. |
| **Edge / Local (`GTX 1050`, móvil)** | `2B Q4_K_M` (`1,18 GiB`, **`36,2 tok/s`**) y `4B Exp 007` (`1,45 GiB`, **`18,6–21,9 tok/s`**) corren reales en 2 GB VRAM. | `20B Q4_K_M` (`~11–13 GB`) no cabe en GPUs domésticas de 4–8 GB; y el `9B v3` (`5,23 GiB`) cae a `7,2 tok/s` en CPU. |
| **Conocimiento factual de cola larga** | Mejora hechos frecuentes cubiertos en `synth_qa` / `lora_train_d`, aunque es vulnerable a alucinación fuera de muestra. | **Ventaja clara del `20B`:** con `~14–20B` parámetros en expertos + `6,14 GB` PLE n-gram (`B_c=1,5M`), retiene mejor hechos oscuros (`HEAD-QA`, leyes BOE, bioquímica rara, nomenclatura) que un `4B` con `3,57B` params no-emb. |
| **Idiomas raros y razonamiento multi-salto** | Sólido en **ES/EN** (los 2 idiomas del gateway). | **Ventaja del `20B/35B`:** mayor capacidad para cruzar 2–3 disciplinas inéditas a la vez o responder en idiomas terciarios; además `Qwen3.5` comparte riesgo de bugs tempranos en LoRA de GDN en `vLLM` (mitigable con `S0-B` o `Qwen3-4B`). |

### 5.2 Trampas técnicas específicas a vigilar antes de gastar 1 dólar
1. **Riesgo de sobreajuste a plantilla en el `4B` (lección directa de `b3_4`):** en `b3_4 v3`, el `<think>` PPL cayó artificialmente a `2,18` por debajo del `4,64` del teacher al memorizar cabeceras de OpenR1. En Opción B, si la destilación SFT entrena solo sobre trazas `<think>` de un único formato y se evalúa con `enable_thinking=False` (el protocolo actual de `gen_pack_header.json`), **el modelo puede sufrir desajuste tren-inferencia o ignorar la orden de respuesta directa**! Es obligatorio mezclar en `lora_train_d` pares **sin `<think>`** (para `mc`, `numeric`, `ESCRITURA`, respuestas concisas) junto a pares **con `<think>`** (para `open` y código complejo), replicando exactamente el modo dual que ya usa `Qwen3.5`.
2. **Peso muerto del vocabulario (`248.320` tokens) en `0.8B` y `2B`:** en `0.8B`, el `lm_head` consume `~34 %` del cómputo y memoria; en `2B`, el `27 %`; en `4B`, solo el `15,1 %`. **Conclusión:** no bajar de `2B` para producción en servidor (y usar **`4B`** como base principal en L4; dejar `2B` solo si se exige `Q4_K_M` sin técnicas mixtas en 2 GB VRAM).
3. **Bug `expand_packed_lora` en `Qwen3.5` GDN:** si `S0-B` falla en vLLM al cargar LoRAs sobre `in_proj_qkv` / `in_proj_z`, no insistir en debuggear kernels CUDA en Modal: o se actualiza digest de vLLM, o se entrenan LoRAs solo sobre `self_attn + mlp` (probado estable) o se fusionan en `B2-3` clústeres.

### 5.3 Veredicto honesto (Producto + CV) y los 2 experimentos piloto mínimos (`<= 7,24 USD`)

- **Para Producto (`topology-moe-gateway` en `moe.theunixroot.dev`):**
  La **Arquitectura B1 (`Qwen3.5-4B` + 8 LoRAs en 1× L4 a `0,74 USD/h`)** es drásticamente superior a `Qwen4-20B` en L40S en economía de demo (`10,81 h` vs `4,02 h` por cada `8 USD`, `308` arranques fríos vs `47`), tiempo de despertar (`~35 s` vs `~215 s`) y capacidad de servir **todos los 8 LoRAs residentes sin thrashing** (`0,91 GiB` vs `~10,8 GB`). Si `B1-4B` iguala o supera al `20B` curado en `CODIFICACION` y `ESCRITURA` y retiene `>= 90–95 %` en `FINANZAS` / `LONGEVIDAD`, pasa a ser el motor `self_hosted` primario del gateway (con `DeepSeek-V4.1` / `Gemma-4-26B` como failover o tier `xl`).
- **Para el CV y artículo técnico:**
  Un experimento cara a cara —**"Poda estructural MoE (`35B → 20B/9B`) vs. Destilación densa de micro-LLMs (`35B → 4B/2B`) bajo un presupuesto estricto de `30 USD/mes`"**— tiene mucho más valor diferencial de ingeniería *AI Infra* que presentar solo la escalera de poda: demuestra criterio económico, detección temprana de paredes físicas (esqueleto MoE + PLE + KV LCM + LoRA en 144 expertos) y validación con el mismo harness y los mismos gates estadísticos.

**Plan accionable mínimo de 2 experimentos piloto (`7,24 USD` totales; `3,84 USD` solo Exp. 1) para ejecutar con el saldo restante o el próximo mes:**

1. **Piloto A — Validación `S0-B` + Control Virgen vs Sequence-SFT en `Qwen3.5-4B` (`3,84 USD`):**
   - **Dominios:** `CODIFICACION` (`444` ítems obj., `1b = 0 %`) + `FINANZAS` (`407` ítems obj., `1b = -18 pp` en `FinQA`). *(Opcional añadir `LONGEVIDAD + NUTRICION` si se prioriza el eje biomédico).*
   - **Pasos:** `S0-B` LoRA probe en L4 (`0,25 USD`) → `gen_eval` de `Qwen3.5-4B` virgen (`0,45 USD`) → `synth_qa` H200 `~2.000` docs en los 2 dominios (`0,95 USD`) → entreno 2 LoRAs `r=32` SFT en L40S (`1,10 USD`) → `gen_eval` destilado (`0,45 USD`) + margen (`0,64 USD`).
   - **Decisión inmediata:** comprueba en <1 tarde si `4B` virgen/SFT ya bate a `1b` (`34,3 %`) y se acerca a `0` (`68,65 %`).
2. **Piloto B — Ablación Logit-KL Top-64 + Paridad Edge `Qwen3.5-2B` (`+3,40 USD`, acumulado `7,24 USD`):**
   - Aprovecha exactamente los mismos 2 dominios para aislar cuánto añade la **destilación KL token-a-token con Top-64 cacheados del `35B`** (`+0,55 USD` prefill H200 + `+1,40 USD` entreno KL L40S + `+0,35 USD` eval) y mide `Qwen3.5-2B` destilado (`+0,75 USD` entreno + `+0,35 USD` eval) para validar la exportación `Q4_K_M` en la `GTX 1050` local a `0 EUR`.
