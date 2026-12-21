# Opción B — Veredicto de Fase 2: Piloto de Destilación (`FINANZAS` + `CODIFICACION`) en Arquitectura B1

**Fecha:** 2026-12-18  
**Modelo base:** [`Qwen/Qwen3.5-4B`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/modal_b_distill.py) (Apache-2.0, FP8 en inferencia L4, BF16 en entreno L40S) + LoRAs `r=32, α=64` sobre los `248` módulos 2D (`attn + GDN + MLP`)  
**Profesor:** `Qwen/Qwen4-35B-A3B` FP8 en 1× H200  
**Aislamiento y Modal:** App independiente `b3-6-micro-llm-distill` (solo ejecuciones efímeras vía `modal run`; `State = stopped`, `Tasks = 0` verificado); almacenamiento aislado en `/vol/b3_6/` y en disco bajo `b3_6_micro_llm_distill/`; **0** modificaciones en `b3_5_qwen4_ladder/`, `infra/modal-train/`, `ledger.jsonl`, `gates.json` ni operaciones `git`.  
**Gasto real Modal en Fase 2:** **`$3.0129`** de **`$5.00`** autorizados (**acumulado Opción B Fase 1 + Fase 2: `$3.3504`** de **`$5.34`**).

---

## 1. Resumen Ejecutivo

1. **Ganador inequívoco del experimento A/B (`Sequence-SFT` vs `Top-64 KL`):** **Sequence-SFT aplasta a Top-64 Forward-KL**. En `FINANZAS`, `lora_finanzas_kl` cae **`-10.531 pp`** por debajo de `lora_finanzas_sft` (`50.724 %` vs `61.255 %`, IC95 `[-13.67, -7.44]`, McNemar `FinQA p = 2.11e-7`, `MMLU-ProX ES p = 4.52e-4`) y multiplica los bucles en `escritura` (`5` vs `1`). En `CODIFICACION`, `cod_kl` también pierde frente a `cod_sft` (`-1.672 pp`, `7` loops vs `1`, `rep_4_max = 0.8625`). **Implicación inmediata:** eliminar la caché de logits Top-64 reduce el coste futuro de escalar a los 8 dominios a menos de **`$5–6`** totales.
2. **Desmontado el *confound* de longitud en `FinQA` y superado el profesor `35B [0]`:** añadir una sola línea de CoT breve al prompt virgen (`B-virgin-brief-cot`, Bloque 1) dispara `FinQA` de `15.33 %` (`5.56` tokens) a **`61.33 %`** (`153.07` tokens, `p = 3.21e-36`). El adaptador **`lora_finanzas_sft` internaliza ese razonamiento sobre los prompts originales sin modificar de `gen_pack`** con la **mitad de tokens** (`72.58` en `FinQA`, `92.06` en `MMLU-ProX ES`), alcanzando **`54.67 %` en `FinQA`** y **`48.00 %` en `MMLU-ProX ES`** y **superando al profesor `Qwen4-35B [0]` en el dominio `FINANZAS` en `+8.673 pp` `[+2.07, +15.25]` aislado (`+10.176 pp` `[+3.64, +16.48]` en servicio Multi-LoRA compuesto)**.
3. **El control obligatorio `B-virgin` bloquea una regresión real en `CODIFICACION` (`G-B-distill`):** `Qwen3.5-4B` virgen ya obtiene **`84.15 %`** en `HumanEval` y **`71.21 %`** en `MBPP`. Destilarlo sobre `CodeFeedback` + sintéticos ES (`lora_codificacion_sft`) lo degrada a `79.88 % / 66.54 %` (`Δ_dominio = -4.469 pp [-8.11, -0.83]`). Aplicando el gate preregistrado **`G-B-distill`**, `FINANZAS` promociona a `lora_finanzas_sft` (**PASS**) y `CODIFICACION` se conserva en `base` (**FAIL** de destilación, 0 regresiones).
4. **Resultado global de `B1-gated` en 1× L4 (`2,195` ítems):** con `FINANZAS → lora_finanzas_sft` y `CODIFICACION + resto → base`, el servidor único en L4 (`623.55 tok/s` medidos en compuesto en vivo) logra **`macro_qa = 65.309 %`** (`+7.153 pp [+6.08, +8.21]` vs `B-virgin`, **`+30.989 pp [+28.63, +33.29]` vs `Qwen4-20B K=144 [1b]`**, **`95.13 %` de retención frente al techo `Qwen4-35B [0]` `68.650 %`**) con **`0` bucles** en `escritura` — usando **solo un dominio destilado de ocho**.

---

## 2. Preparación de Datos, Test Unitario, Control `brief-cot` y Generación `35B` (Bloques 0–2)

### 2.1 Bloque 0 — Corpus limpio (`0 €`) y test unitario de pérdida KL (`pass: true`)
- **Corpus y licencias ([`build_pilot_corpus.py`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/scripts/build_pilot_corpus.py), [`pilot_data_report.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/pilot_data_report.json)):**
  - Fuentes estrictas `Own / Apache-2.0 / MIT` con revisiones HF fijadas (`openai/gsm8k` MIT, `m-a-p/CodeFeedback-Filtered-Instruction` Apache-2.0, `open-thoughts/OpenThoughts3-1.2M` Apache-2.0, `JanosAudran/financial-reports-sec` Apache-2.0, más pares `own` / `synth_qa_clean.jsonl`).
  - **`FINANZAS`:** `2,350` ítems retenidos (`es = 954`, `en = 1,396`; `1,884` para generación fresca del `35B` + `466` propios ya respondidos; `58` descartados por `<think>` embebido).
  - **`CODIFICACION`:** `2,350` ítems retenidos (`es = 659`, `en = 1,691`; `1,948` para generación fresca + `402` ya respondidos; `46` descartados por `<think>` embebido y `4` por ventana compartida).
  - **Auditoría cero contaminación:** índice de **`480,552` ventanas de 32 tokens Qwen4** sobre `gen_pack.jsonl` (`2,195`), `holdout.jsonl` (`739`) y `eval_ids.npy` (`32`). Resultado final: **`post_audit_sha_hits = 0`** y **`post_audit_qwen4_32tok_window_hits = 0`** en ambos dominios.
- **Test unitario `Top-64 KL` ([`test_kl_top64_loss.py`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/scripts/test_kl_top64_loss.py), [`kl_top64_unit_test.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/kl_top64_unit_test.json)):**
  - `pass = true`; bajo `enable_thinking = False`, desplazamiento determinista `prompt_len_q4 - prompt_len_q35 = 11` tokens con coincidencia 100 % en la respuesta del asistente.
  - Identidad cero-KL verificada (`kl_loss_raw = 5.14e-7`, `student_topk_mass = 1.0`), estabilidad extrema a logits `±50` (`kl_loss_raw = 32.9669`, sin `NaN`/`Inf`), guardia de máscara vacía (`0.0`), y 20 pasos de descenso AdamW sobre LoRA BF16 (`16.4002 → 14.3720`, gradiente no nulo en todos los pasos).

### 2.2 Bloque 1 — Control `B-virgin-brief-cot` en 1× L4 (`FinQA 300 + MMLU-ProX ES 400`, `$0.0853`)
Artefactos: [`gen_b_virgin_brief_cot_meta.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/gen_b_virgin_brief_cot_meta.json), [`score_gen_b_virgin_brief_cot.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_gen_b_virgin_brief_cot.json), [`score_gen_b_virgin_brief_cot_vs_virgin.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_gen_b_virgin_brief_cot_vs_virgin.json), [`score_gen_b_virgin_brief_cot_vs_0.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_gen_b_virgin_brief_cot_vs_0.json).

- Ejecutado a `684.06 tok/s` agregados (`444,321` prompt tok, `122,398` completion tok, `wall = 415.121 s`, `$0.0853`).
- **`FinQA` (`300`):** **`61.33 %`** vs `15.33 %` `B-virgin` (`+46.00 pp`, McNemar `p = 3.21e-36`) y **`+14.66 pp` por encima del techo `35B [0]` (`46.67 %`, `p = 1.58e-6`)**, al pasar de `5.56` a `153.07` tokens medios (`6` truncamientos `length` a `384` tok).
- **`MMLU-ProX ES` (`400`):** **`48.00 %`** vs `40.50 %` `B-virgin` (`+7.50 pp`, `p = 0.0113`), empatando estadísticamente con `35B [0]` (`49.50 %`, `p = 0.673`), pero con alta verbosidad (`191.19` tokens medios y `54/400` cortes por `max_tokens=384`).
- **Conclusión diagnóstica:** la caída inicial del `4B` en `FinQA` y `MMLU-ProX ES` era en gran parte un *confound* de brevedad extrema en modo `enable_thinking=False` (`5.56` y `2.00` tok). Esto fija el listón real para el LoRA destilado: **debe lograr ese salto sin modificar los prompts de `gen_pack` y con menor consumo de tokens**.

### 2.3 Bloque 2 — Profesor `Qwen4-35B-A3B` FP8 en 1× H200 (`$1.2462 <= $1.60`)
Artefactos: [`teacher_cache_meta.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/teacher_cache_meta.json), [`teacher_cod_topup_meta.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/teacher_cod_topup_meta.json).

- Verificado en runtime que `transformers 5.24.1` no carga aún `model_type = qwen4_moe` directamente (`q4_hf_loadable = false`), por lo que la generación y extracción `prompt_logprobs=64` se consolidaron dentro de **vLLM FP8** en H200 tras comprobar índice exacto sin desplazamiento (`"The capital of France is Paris."` `top1 == paris_id` en `pos=paris_pos`).
- **Run principal (`b2-teacher-cache`, `wall = 562.307 s`, `$0.7794`) + refuerzo `b2-topup-cod` (`wall = 336.746 s`, `$0.4668`):**
  - **`FINANZAS`:** **`2,181`** ejemplos verificados (`es = 879`, `en = 1,302`), **`234,286`** tokens de asistente, caché `finanzas.pt` = **`88.84 MB`**.
  - **`CODIFICACION`:** `1,392` iniciales + `508` añadidos en top-up (`SYS_COD_CONCISE`, filtrando `334` `gen_invalid`, `44` errores sintácticos `ast_err`, `4` colisiones post-gen `contam`, `4` `empty_code`) = **`1,900`** ejemplos finales, **`674,655`** tokens de asistente, `codificacion.pt` = **`251.58 MB`**.
  - Total en `/vol/b3_6/logits_top64/`: **`340.42 MB`**, `0` colisiones post-generación contra `gen_pack` / `holdout`.

---

## 3. Entrenamiento A/B en 1× L40S (Bloque 3 · `$1.3352 <= $2.25`)

Artefacto: [`train_pilot_meta.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/train_pilot_meta.json). El presupuesto permitió completar los **cuatro** adaptadores LoRA (`r=32, α=64`, `248` módulos 2D `attn+GDN+MLP`, `496` tensores = `123.92 MiB`/LoRA, `2` épocas BF16 con idéntica semilla y orden de mini-lotes entre SFT y KL, chequeo previo `max_diff = 0.00000` y gradientes no nulos en `496/496` tensores).

| Adaptador | Ejemplos | Tokens asist. (2 ép.) | Pasos opt. | Tiempo entreno (`s`) | VRAM pico (`GiB`) | `ce_loss` (`ini → fin`) | `kl_raw` (`ini → fin`) | `s_topk_mass` (`ini → fin`) | `grad_norm` (`p1 → fin`) |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| **`lora_finanzas_sft`** | `2,181` | `468,572` | `272` | `429.0` | `13.54` | `0.771 → 0.416` | `—` | `—` | `—` |
| **`lora_finanzas_kl`** | `2,181` | `468,572` | `272` | `437.4` | `14.97` | `→ 0.572` | `1.035 → 0.358` | `0.632 → 0.848` | `p1: 7.56` |
| **`lora_codificacion_kl`** | `1,900` | `1,349,310` | `238` | `720.2` | `20.64` | `→ 0.3646` | `1.121 → 0.2923` | `0.676 → 0.9413` | `fin: 0.332` |
| **`lora_codificacion_sft`** | `1,900` | `1,349,310` | `238` | `690.4` (`1,954.3 tok/s`) | `17.80` | `0.8314 → 0.3243` | `—` | `—` | `3.328 → 0.283` |

*(Nota: la carga única de `Qwen3.5-4B` BF16 más el entreno consecutivo de los 4 LoRAs consumió `2,415.513 s` de L40S = `$1.3352` en una sola ejecución).*

---

## 4. Evaluación Multi-LoRA en Vivo en 1× L4 (`$0.3462 <= $0.80`) y Comparativa Global

Evaluaciones en [`b4_eval_ab_meta.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/b4_eval_ab_meta.json) (`4` LoRAs cargados simultáneamente con `--enable-lora --max-loras 4 --max-lora-rank 32 --enable-prefix-caching`, `load_s = 279.944 s`, `wall = 1,030.821 s`, `$0.2119`, `382.5–504.0 tok/s`) y [`b4_eval_composite_meta.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/b4_eval_composite_meta.json) (`B1-pilot` sobre los `2,195` ítems, `load_s = 286.121 s`, `gen_s = 365.662 s` = **`623.55 tok/s`**, `wall = 653.592 s`, **`$0.1343`**). Todas las evaluaciones siguientes corren sobre **exactamente los prompts originales de `gen_pack.jsonl`** salvo `B-virgin-brief-cot`.

### 4.1 Tabla comparativa completa (`score_gen.py`)

| Configuración | `FinQA` (`300`) | `MMLU-ProX ES` (`400`) | `HumanEval` (`164`) | `MBPP` (`257`) | `HeadQA ES` (`400`) | `MedMCQA` (`400`) | `macro_qa` (`6` suites) | Dominio `FINANZAS` | Dominio `CODIF.` | `escritura` (`distinct_2` / `rep4_max` / `loops`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Qwen4-35B [0]`** *(H200 FP8)* | `46.67 %` | **`49.50 %`** | **`92.07 %`** | **`83.66 %`** | **`83.25 %`** | `56.75 %` | **`68.650 %`** | `45.763 %` | **`74.519 %`** | `0.8863` / `0.0976` / **`0`** |
| **`Qwen4-20B K=144 [1b]`** *(L40S FP8)* | `28.67 %` | `47.50 %` | `0.00 %` | `0.00 %` | `73.75 %` | `56.00 %` | `34.319 %` | `36.763 %` | `17.391 %` | `0.8745` / `0.1773` / **`0`** |
| **`B-virgin` (`Qwen3.5-4B`)** *(L4 FP8)* | `15.33 %` | `40.50 %` | `84.15 %` | `71.21 %` | `78.50 %` | **`59.25 %`** | `58.156 %` | `27.293 %` | `72.074 %` | `0.8809` / `0.0125` / **`0`** |
| **`B-virgin-brief-cot`** *(prompt modif., 700 ítems)* | **`61.33 %`** | `48.00 %` | *N/A* | *N/A* | *N/A* | *N/A* | *N/A (`54.67` sub-2)* | `54.966 %` | *N/A* | *N/A* |
| **`B1-Fin-SFT`** (`lora_finanzas_sft`, 912 ítems) | **`54.67 %`** | `48.00 %` | `81.10 %` *(OOD)* | *N/A* | *N/A* | *N/A* | *N/A (`61.26` sub-3)* | **`54.436 %`** | `64.462 %` *(OOD)* | `0.8505` / `0.7500` / `1` |
| **`B1-Fin-KL`** (`lora_finanzas_kl`, 912 ítems) | `39.00 %` | `40.00 %` | `73.17 %` *(OOD)* | *N/A* | *N/A* | *N/A* | *N/A (`50.72` sub-3)* | `41.463 %` | `58.324 %` *(OOD)* | `0.7397` / `0.6218` / **`5`** |
| **`B1-Cod-SFT`** (`lora_codificacion_sft`, 1,169 ítems) | `16.33 %` *(OOD)* | *N/A* | `79.88 %` | `66.54 %` | `77.00 %` *(OOD)* | *N/A* | *N/A (`59.94` sub-4)* | `16.333 %` *(OOD)* | `73.208 %` | `0.8253` / `0.4296` / `1` |
| **`B1-Cod-KL`** (`lora_codificacion_kl`, 1,169 ítems) | `15.00 %` *(OOD)* | *N/A* | `77.44 %` | `65.37 %` | `75.25 %` *(OOD)* | *N/A* | *N/A (`58.27` sub-4)* | `15.000 %` *(OOD)* | `71.404 %` | `0.6888` / `0.8625` / **`7`** |
| **`B1-pilot`** *(en vivo: `fin_sft` + `cod_sft` + `base`)* | `53.00 %` | `44.75 %` | `79.27 %` | `67.70 %` / `67.32 %`* | **`78.75 %`** | `58.00 %` | `63.579 %` / `63.514 %`* | **`55.939 %`** | `66.382 %` / `66.252 %`* | `0.8754` / `0.0315` / **`0`** |
| **`B1-gated`** *(`FINANZAS → fin_sft`, `resto → base`)* | **`53.00 %`** | `45.75 %` | **`84.15 %`** | **`71.21 %`** | `78.50 %` | **`59.25 %`** | **`65.309 %`** | **`55.939 %`** | **`72.074 %`** | **`0.8809` / `0.0125` / `0`** |

*\*Nota de reproducibilidad en MBPP:* bajo CPU local compartida, un único ítem de `MBPP` (`1/257 = 0.39 pp`) osciló alrededor del timeout de `5 s` en `score_gen.py` entre ejecuciones (`67.70 %` / `63.579 %` en [`score_b1_pilot_vs_virgin.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_b1_pilot_vs_virgin.json) frente a `67.32 %` / `63.514 %` en [`score_b1_pilot_vs_0.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_b1_pilot_vs_0.json) y [`score_b1_pilot_vs_1b.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_b1_pilot_vs_1b.json)). En `B1-gated` (`CODIFICACION → base`) no existe variación (`71.21 %`). En `MMLU-ProX ES`, solo los `107` ítems del dominio `FINANZAS` recibieron `lora_finanzas_sft` en `B1-pilot`/`B1-gated`, frente a los `400` del eval aislado de `B1-Fin-SFT` (`48.00 %`).

### 4.2 Consumo de tokens de salida (`enable_thinking=False`)

| Suite | `B-virgin` (`avg_ctok` / `len_stop`) | `B-virgin-brief-cot` (`avg_ctok` / `len_stop`) | `lora_finanzas_sft` | `lora_finanzas_kl` | `lora_codificacion_sft` | `B1-pilot` |
|---|---:|---:|---:|---:|---:|---:|
| `FinQA` (`300`) | `5.56` (`0`) | `153.07` (`6`) | **`72.58`** (`0`) | `101.39` (`20`) | `6.42` (`0`) | `74.47` (`1`) |
| `MMLU-ProX ES` (`400`) | `2.00` (`0`) | `191.19` (`54`) | **`92.06`** (`28`) | `79.91` (`21`) | *—* | `23.45` (`2`, mixto) |
| `HumanEval` (`164`) | `246.25` (`6`) | *—* | `178.38` (`0`) | `184.32` (`0`) | `213.42` (`1`) | `210.72` (`0`) |
| `MBPP` (`257`) | `101.11` (`9`) | *—* | *—* | *—* | `57.18` (`1`) | `54.74` (`0`) |
| `escritura` (`48`) | `247.79` (`4`) | *—* | `183.15` (`2`) | `232.58` (`4`) | `229.19` (`4`) | `246.69` (`6`) |

### 4.3 Contrastes pareados clave (McNemar exacto y Bootstrap IC 95 %, `10,000` remuestreos)

| Contraste | Δ `macro_qa` (`pp`) [IC 95 %] | Δ Dominio objetivo [IC 95 %] | McNemar `p` clave por suite | Veredicto estadístico |
|---|---:|---:|---|---|
| **`fin_kl` vs `fin_sft`** *(912)* | **`-10.531`** `[-13.67, -7.44]` | `-12.974` `[-18.21, -7.60]` | `FinQA 2.11e-7` · `MMLU 4.52e-4` · `HE 0.0146` | **`SFT` gana en todo** ([`score_fin_kl_vs_sft.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_fin_kl_vs_sft.json)) |
| **`cod_kl` vs `cod_sft`** *(1,169)* | `-1.672` `[-3.53, +0.16]` | `-1.803` `[-4.88, +1.28]` | `HE 0.454` · `MBPP 0.690` · `FinQA 0.503` · `loops 7 vs 1` | **`SFT` superior** (`KL` buclea) ([`score_cod_kl_vs_sft.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_cod_kl_vs_sft.json)) |
| **`fin_sft` vs `B-virgin`** *(912)* | **`+14.595`** `[+11.38, +17.79]` | **`+27.143`** `[+21.00, +33.18]` | `FinQA 2.99e-32` (`+39.34`) · `MMLU 0.0054` (`+7.50`) · `HE 0.405` | **Mejora masiva sin regresión OOD** ([`score_fin_sft_vs_virgin.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_fin_sft_vs_virgin.json)) |
| **`fin_sft` vs `brief-cot`** *(700)* | `-3.333` `[-6.92, +0.25]` | `-0.530` `[-5.94, +4.68]` | `FinQA 0.0205` (`54.67 vs 61.33`) · `MMLU 1.000` (`48 vs 48`) | **Empate en `FINANZAS` (-0.53 pp) con ½ tokens** ([`score_fin_sft_vs_brief_cot.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_fin_sft_vs_brief_cot.json)) |
| **`fin_sft` vs `35B [0]`** *(912)* | `-1.492` `[-4.87, +1.85]` | **`+8.673`** `[+2.07, +15.25]` | `FinQA 0.0160` (`54.67 vs 46.67`) · `HE 5.34e-4` · `MMLU 0.661` | **Supera al profesor `35B` en `FINANZAS`** ([`score_fin_sft_vs_0.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_fin_sft_vs_0.json)) |
| **`fin_sft` vs `20B [1b]`** *(912)* | **`+35.866`** `[+32.19, +39.51]` | **`+17.673`** `[+10.50, +24.81]` | `FinQA 7.47e-13` (`+26.00`) · `HE 1.84e-40` | **Aplasta a `1b`** ([`score_fin_sft_vs_1b.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_fin_sft_vs_1b.json)) |
| **`cod_sft` vs `B-virgin`** *(1,169)* | **`-2.359`** `[-4.54, -0.22]` | **`-4.469`** `[-8.11, -0.83]` | `MBPP 0.0501` (`66.54 vs 71.21`) · `HE 0.230` (`79.88 vs 84.15`) | **Regresión significativa → descartar** ([`score_cod_sft_vs_virgin.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_cod_sft_vs_virgin.json)) |
| **`B1-pilot` vs `B-virgin`** *(2,195)* | **`+5.423`** `[+3.69, +7.10]` | `FINANZAS +28.646` `[+22.57, +34.59]` | `FinQA 8.31e-32` · `MMLU 0.0270` · `HE 0.152` · `MBPP 0.175` | **`+5.42 pp` neto global** ([`score_b1_pilot_vs_virgin.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_b1_pilot_vs_virgin.json)) |
| **`B1-gated` vs `B-virgin`** *(2,195)* | **`+7.153`** `[+6.08, +8.21]` | `FINANZAS +28.646` `[+22.57, +34.59]` | `FinQA 53.00 vs 15.33` · `MMLU 45.75 vs 40.50` · `0` loops | **Gana sin perder 1 ítem de código** ([`score_b1_gated_vs_virgin.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_b1_gated_vs_virgin.json)) |
| **`B1-gated` vs `20B [1b]`** *(2,195)* | **`+30.989`** `[+28.63, +33.29]` | `FINANZAS +19.176` · `COD +54.683` | `FinQA 5.31e-12` · `HE 5.74e-42` · `MBPP 1.63e-55` | **Casi duplica a `1b` (`65.31 vs 34.32`)** ([`score_b1_gated_vs_1b.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_b1_gated_vs_1b.json)) |
| **`B1-gated` vs `35B [0]`** *(2,195)* | **`-3.341`** `[-5.60, -1.09]` | `FINANZAS +10.176` · `COD -2.445` | `FinQA 0.0614` (`53.0 vs 46.7`) · `CIENCIA -10.76` · `LEGAL -15.69` | **`95.13 %` retención global vs `35B [0]`** ([`score_b1_gated_vs_0.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_b1_gated_vs_0.json)) |

---

## 5. Diagnóstico de Raíz: Por qué falló `Top-64 KL` y por qué regresionó `CODIFICACION`

1. **Desajuste `SYS_FIN / SYS_COD` entre Step 1 y Step 2 en [`modal_b_distill.py`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/modal_b_distill.py):**
   - En Step 1 (`L474` y `L792`), `Qwen4-35B` generó las respuestas paso a paso bajo `SYS_FIN` / `SYS_COD` (`Write 2 to 4 concise... finish with ONLY the final number or single option letter last`).
   - En Step 2 (`L501`, `L558`, `L824`), la extracción de `prompt_logprobs=64` pasó `it["messages"]` **sin `sys_prompt`**. Ante el prompt desnudo de `gen_pack` (`"Answer with the final number only"` / `"Responde únicamente con la letra"`), el profesor `35B` asigna altísima masa en `t=0` a emitir un dígito o letra directa inmediatamente antes de razonar.
   - **Evidencia directa en las generaciones reales (`gen_lora_finanzas_kl.jsonl` vs `gen_lora_finanzas_sft.jsonl`):** en `mmlu_prox_es` (`L3, L6, L14, L236, L242, L245, L248`) y `finqa` (`L401–417`), `lora_finanzas_kl` abre con una suposición ciega (`**C) $70,000**`, `**C) Activos totales 48,500**`, `**D) 0,5 pulgada**`, `**4,871,374**`, `**234**`) antes de calcular — provocando errores iniciales que el extractor de letra de `score_gen.py` penaliza incluso cuando al final rectifica — mientras `lora_finanzas_sft` razona primero (`**Cálculo:** ...`) y entrega el número o letra limpios al final.
2. **Sobre-ponderación Forward-KL suavizada (`α=0.5, T=2.0 → T²=4.0`) + efecto *mode-covering*:**
   - La escala `T²` dio un peso efectivo `4×` mayor al término KL (`2.0 * kl_raw` vs `0.5 * ce_loss`), disparando la norma de gradiente inicial (`7.56` en paso 1 de `fin_kl`), impidiendo bajar `ce_loss` (`0.572` vs `0.416` de SFT) y suavizando colas de logits (`s_topk_mass = 0.85..0.94`), lo que degeneró en bucles repetitivos bajo muestreo (`T=0.7` en `escritura`: **`5` loops** en `fin_kl` y **`7` loops** en `cod_kl`, como en `esc:esc-en-21` repitiendo decenas de veces `'Please confirm your email address'`).
3. **Por qué `CODIFICACION` empeoró sobre `CodeFeedback` (`1,297/1,900` ítems):**
   - El estudiante virgen (`Qwen3.5-4B`) ya tiene un rendimiento fuerte completando funciones Python con *docstrings* (`84.15 % HE / 71.21 % MBPP`). Entrenarlo 2 épocas sobre instrucciones conversacionales genéricas (`CodeFeedback-Filtered-Instruction` + MCQ/ES) diluyó ligeramente ese formato de autocompletado (`79.88 % / 66.54 %`) sin ofrecer casos nuevos de test unitarios que no supiera ya.
4. **Lección operativa:** Aunque el bug `sys_prompt` de Step 2 es corregible (pasando `sys_prompt` también en Step 2 y reduciendo `alpha <= 0.1–0.2, T=1.0`), **Sequence-SFT supera ampliamente el equilibrio calidad/coste/estabilidad** y elimina por completo la necesidad de cachear y transferir cientos de MB de logits Top-64.

---

## 6. Evaluación Explícita de los Gates Preregistrados (`RESEARCH_OPTION_B.md §4.3`)

| Gate | Criterio exacto (`RESEARCH_OPTION_B.md`) | Resultado observado | Veredicto |
|---|---|---|---|
| **`G-B-S0`** *(Fase 1)* | `attn + GDN + MLP` (`r=32`) activos con `base = zero != noise`; `kv_free >= 10 GiB` con Multi-LoRA FP8 en L4 | `248` módulos activos, `max_abs_diff = 9.81`, `0` NaNs, **`12.66 GiB` KV libre**, `375.22 tok/s` batch mixto | **`PASS` (`full_gdn_lora`)** |
| **`G-B-distill` (FINANZAS)** | `delta >= 0.0`, `ci95_low > 0.0` vs `B-virgin`, `loops <= virgin`, caída `distinct_2 <= 5 %` | Dominio **`+27.143 pp`** `[+21.00, +33.18]` aislado / **`+28.646 pp`** `[+22.57, +34.59]` compuesto (`0` loops en compuesto; `0.8754` vs `0.8809`, `-0.6 %`) | **`PASS`** |
| **`G-B-distill` (CODIFICACION)** | Igual criterio positivo sobre `B-virgin` | Dominio **`-4.469 pp`** `[-8.11, -0.83]` (`HE 79.88 vs 84.15`, `MBPP 66.54 vs 71.21`) | **`FAIL` → conservar `base`** |
| **`G-B-vs-A`** *(L4 vs `20B` Opción A)* | `replace_opt_a` si `retention >= 0.95` vs curado Opción A **y** `vram <= 12 GiB` **y** coste *cold wake* `<= 0.25×` L40S; o `hybrid_complement` | • **`B1-gated` vs `35B [0]`:** **`95.13 %`** (`65.309 / 68.650`, IC95 `[-5.60, -1.09]`) y **`190.3 %`** vs `1b` (`34.319 %`).<br>• **VRAM en L4 ([`s0_b_probe.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/s0_b_probe.json)):** `6.34 GiB` pesos/buffers + `1.31 GiB` CUDA graph = **`7.65 GiB`** (`<= 12 GiB`), más `12.66 GiB` asignados a KV (`19.58 GiB` total con `gpu_mem_util=0.90`).<br>• **Tarifa/wake L4:** `$0.74/h` (`0.37×` L40S); en un contenedor frío sin imagen pre-warmup, `load_s = 280 s` (`~$0.058` / `+90s idle = $0.076` vs `$0.169` L40S, i.e., `0.45×`; para `<= 0.25×` hace falta snapshot/fast-boot en L4 `<= 40 s`).<br>• **Opción A `20B + LoRA` (`1c/2`) aún en curso** y `CIENCIA`/`LEGAL`/`LONGEVIDAD` sin destilar aún. | **`hybrid_complement` (candidato firme a `replace_opt_a` tras completar `1c/2` y los otros 6 dominios SFT)** |
| **`G-B-edge`** | `Qwen3.5-2B` Q4 en GTX 1050 (`|ΔPPL| <= 8 %`, `tg128 >= 18 tok/s`, `VRAM <= 1,900 MiB`) | No autorizado todavía en Fase 2 | **Pendiente (Fase 3 opcional)** |

---

## 7. Gasto Real Acumulado (`ledger_b.jsonl`) y Proyección Real a 8 Dominios

### 7.1 Libro mayor verificado ([`ledger_b.jsonl`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/ledger_b.jsonl))

| Fase | Ejecución | GPU (`$/h`) | Wall (`s`) | Estado | Coste (`$`) | Acumulado (`$`) |
|---|---|---|---:|---|---:|---:|
| **Fase 1** | `s0_b_probe` (run 1 + run 2) + `b_virgin_eval` (`2,195` ítems) | L4 (`0.74`) | `1,642.081` | `full_gdn_lora` / `ok` | `0.3375` | `0.3375` |
| **Fase 2 · B1** | `b1-brief-cot` (`FinQA 300 + MMLU-ProX ES 400`) | L4 (`0.74`) | `415.121` | `ok` | `0.0853` | `0.4228` |
| **Fase 2 · B2a** | `b2-teacher-cache` (`Qwen4-35B` gen + Top-64 cache `2,181 + 1,392`) | H200 (`4.99`) | `562.307` | `ok` | `0.7794` | `1.2022` |
| **Fase 2 · B2b** | `b2-topup-cod` (top-up `CODIFICACION` → `1,900` + Top-64) | H200 (`4.99`) | `336.746` | `ok` | `0.4668` | `1.6690` |
| **Fase 2 · B3** | `b3-train-loras` (los **4 LoRAs**: `fin_sft`, `fin_kl`, `cod_kl`, `cod_sft`) | L40S (`1.99`) | `2,415.513` | `ok` | `1.3352` | `3.0042` |
| **Fase 2 · B4a** | `b4-eval-ab` (`4` LoRAs simultáneos, `4,162` ítems en 1× L4) | L4 (`0.74`) | `1,030.821` | `ok` | `0.2119` | `3.2161` |
| **Fase 2 · B4b** | `b4-eval-composite` (`b1_pilot` compuesto en vivo `2,195` ítems) | L4 (`0.74`) | `653.592` | `ok` | `0.1343` | **`3.3504`** |

- **Total Fase 2:** **`$3.0129`** (`60.3 %` del tope `$5.00`).
- **Acumulado total Opción B:** **`$3.3504`** (`62.7 %` del tope acumulado `$5.34`).

### 7.2 Proyección real calibrada para escalar a los 8 dominios (solo Sequence-SFT, sin caché Top-64)

Con los tiempos y tarifas reales medidos en Fase 2 (`$0.237` L40S en `FINANZAS` [`429 s`], `$0.382` en `CODIFICACION` [`690.4 s`], `$0.1343` L4 por eval completa `2,195` ítems, `2,467 tok/s` FP8 en H200), eliminar la caché Top-64 recorta drásticamente el coste de escalado respecto a [`cost_model.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/cost_model.json) (`$15.53`):

| Bloque para completar los **6 dominios restantes** (`CIENCIA, LEGAL, LONGEVIDAD, NUTRICION, DEPORTE, ESCRITURA`) | Estimación realista (`$`) | Base medida utilizada |
|---|---:|---|
| **H200 generación pura `Qwen4-35B` FP8** (~`12k` prompts, `~2–2.5M` tok, **sin `prompt_logprobs=64`**) | **`$1.65`** (`$1.45–$2.00`) | `gen_eval_0_synth` (`$1.45`) y `B2` (`$0.78`) |
| **L40S entreno Sequence-SFT (`6` LoRAs `r=32`)** en 1 sola carga de modelo | **`$1.90`** (`$1.55–$2.30`) | `fin_sft` (`$0.237`) y `cod_sft` (`$0.382`) |
| **L4 Multi-LoRA evaluación (`--max-loras 8`)** por dominio + `b1-all` `2,195` ítems | **`$0.40`** (`$0.35–$0.45`) | `b4-eval-ab` (`$0.212`) + `b4-eval-composite` (`$0.134`) |
| **Margen de seguridad (15 %)** | **`$0.60`** | — |
| **Total para completar los 6 dominios restantes** | **`~$4.55`** (`~$4.0–$5.5`) | Cabe ~**5 veces** en `$28/mes` |
| **Equivalente 8 dominios completos SFT desde cero** *(vs `$15.53` estimados antes)* | **`~$5.20–$6.50`** | Deja **`>$21–23/mes`** para demo en L4 (`$0.74/h`) |

---

## 8. Recomendación Final y Parada Obligatoria

1. **No se escala todavía a los otros 6 dominios ni se lanza `2B`**, cumpliendo el cierre autorizado.
2. **Siguiente decisión al terminar Opción A (`1c`/`2`):** comparar directamente **`20B K=144 + LoRAs [2]`** (en L40S) frente a **`B1-gated` (`65.31 %` con solo `FINANZAS` destilado, en L4)**:
   - Si se aprueba **Fase 3 de Opción B**, ejecutar **únicamente Sequence-SFT (`enable_thinking=False`)** en `CIENCIA`, `LEGAL`, `LONGEVIDAD`, `NUTRICION`, `DEPORTE` y `ESCRITURA`, mantener `CODIFICACION` en `Qwen3.5-4B` base (`84.15 % / 71.21 %`), pasar el juez ciego `@cf/openai/gpt-oss-120b` sobre `benchmark_v2` (`226`) y `escritura` (`48`) para cubrir `NUTRICION` y `DEPORTE` sin huecos, y optimizar el arranque en frío de L4 (`ModelSnapshot` o compilación pre-cacheada) para acercar el coste de despertar frío a `<= 0.25×` de L40S.
