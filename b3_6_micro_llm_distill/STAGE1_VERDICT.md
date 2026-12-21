# Opción B — Veredicto de Fase 1 (Alineación, Sonda `S0-B` Multi-LoRA y Control Virgen `Qwen3.5-4B`)

**Fecha:** 2026-12-17  
**App Modal:** `b3-6-micro-llm-probe` (efímera, sin endpoints vivos; volumen `/vol/b3_6/` aislado)  
**Gasto total Modal consumido en Fase 1:** **`$0.3375`** de **`$1.00`** autorizados (`$0.2236` Bloque 2 + `$0.1139` Bloque 3; saldo no gastado: `$0.6625`)

---

## 1. Resumen Ejecutivo de Gates (Fase 1)

| Bloque | Comprobación | Resultado | Métrica clave observada | Coste |
|---|---|---|---|---|
| **Bloque 1** | Alineación de tokenizador (`Qwen4-35B` vs `Qwen/Qwen3.5-4B`) | **PASS (100 %)** | `10/10` ejemplos reales coinciden **100 % token a token** en toda la respuesta (`<think>` + texto) | **0 €** (local) |
| **Bloque 2** | Sonda `S0-B` Multi-LoRA en **1× L4 (24 GB)** | **`full_gdn_lora`** | FP8 + Prefix Caching + `Config 1 (attn+GDN+MLP, r=32)` activos en el mismo batch a **`375.22 tok/s`** (`12.66 GiB` KV libre) | **`$0.2236`** (`$0.1246` + `$0.0990`) |
| **Bloque 3** | Control `B-virgin` (`Qwen/Qwen3.5-4B` FP8, `2,195` ítems) | **PASS (`+23.84 pp` vs `1b`)** | `macro_qa = 58.156 %` (vs `20B K=144 [1b]` `34.319 %` y `35B [0]` `68.650 %`), **`758.8 tok/s`** en 1× L4 (`320.45 s` gen) | **`$0.1139`** |

**Conclusión principal:**  
La arquitectura **B1 (`Qwen/Qwen3.5-4B` base FP8 + LoRAs `attn+GDN+MLP` servidos con `--enable-lora --max-loras 4 --enable-prefix-caching` en 1× NVIDIA L4)** funciona de extremo a extremo sin fallbacks ni hacks de vocabulario. Además, **sin una sola época de destilación**, `Qwen3.5-4B` virgen ya supera al modelo podado `Qwen4-20B K=144 [1b]` por **+23.837 pp** en `macro_qa` (`58.156 %` vs `34.319 %`, IC 95 % `[+21.59, +26.06]`) y empata o supera en biomedicina (`medmcqa = 59.25 %` vs `56.75 %` del `35B`) y código (`humaneval = 84.15 %` vs `0.00 %` de `1b`), dejando un hueco enorme y atacable mediante destilación en razonamiento cuantitativo y multi-opción en español (`FinQA`: `-31.34 pp`; `LEGAL`: `-15.69 pp`; `MMLU-ProX ES`: `-9.00 pp`).

---

## 2. Bloque 1 — Test de Alineación de Tokenizador (`0 €`)

Artefacto: [`tokenizer_alignment_check.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/tokenizer_alignment_check.json)  
Script: [`test_tokenizer_alignment.py`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/scripts/test_tokenizer_alignment.py)

1. **Vocabulario y tokens especiales:**
   - `Qwen4-35B` (`qwen4_vocab_size = 248320`) y `Qwen/Qwen3.5-4B` (`qwen35_vocab_size = 248044` reportado como vocab base en `Qwen2TokenizerFast`, con `vocab_size = 248320` en `config.json` incluyendo slots especiales) comparten **exactamente los mismos IDs** para todos los tokens de control:
     - `248044`: `<|endoftext|>`
     - `248045`: `<|im_start|>`
     - `248046`: `<|im_end|>`
     - `248068`: `<think>`
     - `248069`: `</think>`
2. **Coincidencia exacta sobre `10` ejemplos reales de `gen_pack.jsonl` (8 dominios) + trazas `<think>...</think>`:**
   - `all_assistant_concat_100pct_exact_match = true` (`10/10`)
   - `all_inner_reasoning_100pct_exact_match = true` (`10/10`)
   - `all_inner_answer_100pct_exact_match = true` (`10/10`)
3. **Diferencia de frontera prompt → assistant (determinista):**
   - `prompt_len_delta_range_q4_minus_q35 = [12, 12]` en los `10` ejemplos: `Qwen4ChatEncoder` antepone por defecto el mensaje de sistema `"Reasoning effort is set to high."` y cierra el prompt en `<|im_start|>assistant\n<think>` (`[248045, 74455, 198, 248068]`), mientras que la plantilla Jinja de `Qwen3.5` no inserta sistema por defecto y cierra en `<|im_start|>assistant\n<think>\n` (`[248045, 74455, 198, 248068, 198]`), además de añadir `\n\n` tras `</think>` (`[198, 198, 271]`).
   - **Trampa detectada para destilación (`inline_think_pitfall`):** si se pasa `<think>...</think>` embebido dentro de `assistant.content` a `Qwen4ChatEncoder`, éste antepone un `<think></think>` vacío y tokeniza el `<think>` interno como texto plano en lugar del ID `248068`. Para Forward-KL Top-K token a token se debe pasar `reasoning_content` + `content` separados o spans pre-tokenizados compartidos.
   - **Implicación:** Queda habilitada **destilación KL token a token directa (Top-64 logits del `35B`)** sin proyección ni pérdida por desajuste de vocabulario.

---

## 3. Bloque 2 — Micro-Sonda `S0-B` Multi-LoRA sobre `Qwen/Qwen3.5-4B` (1× L4)

Artefacto: [`s0_b_probe.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/s0_b_probe.json)  
App Modal: [`modal_b_eval.py`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/modal_b_eval.py)

### Entorno y anatomía real verificada
- **Imagen vLLM exacta:** `vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae` (`vllm 0.1.dev26393+gf247de72b`, `torch 2.14.0+cu132`, `transformers 5.24.1`).
- **GPU:** `NVIDIA L4` (`sm_89` Ada, `23,034 MiB`).
- **Proyecciones lineales 2D en `model.language_model.layers.*` (excluyendo `mtp.*` y torre visual):**
  - `self_attn` (8 capas full attention): `32` pesos (`q_proj`, `k_proj`, `v_proj`, `o_proj`)
  - `linear_attn` / GatedDeltaNet (24 capas): `120` pesos (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`)
  - `mlp` (32 capas): `96` pesos (`gate_proj`, `up_proj`, `down_proj`)
  - **Config 1 (`attn + GDN + MLP`, `r=32`, `lora_alpha=32`):** `248` módulos lineales (`496` tensores LoRA BF16, **`123.92 MiB`** por adaptador). vLLM mapea `Qwen3_5ForConditionalGeneration` (`supports_lora=true`) con `packed_modules_mapping` para `qkv_proj`, `gate_up_proj`, `in_proj_qkvz` (`in_proj_qkv`+`in_proj_z`) e `in_proj_ba` (`in_proj_b`+`in_proj_a`).

### Telemetría comparativa en 1× L4 (`max_model_len=8192`, `gpu_memory_utilization=0.90`, `quantization=fp8`, `enable_prefix_caching=True`)

| Métrica | `Qwen3.5-4B` Base (`base_fp8_pc`) | `Config 1`: Multi-LoRA `attn+GDN+MLP` (`cfg1_full_gdn_fp8_pc`, `max_loras=4`, `r=32`) |
|---|---|---|
| Carga limpia FP8 en Ada `sm_89` | **Sí** (`bf16` no necesario) | **Sí** (`Config 2` fallback no necesaria) |
| Prefix caching (`--enable-prefix-caching`) | **Sí** | **Sí** (`no_prefix_bleed_between_a_and_b = true`) |
| Memoria modelo + buffers vLLM | `4.71 GiB` | `5.45 GiB` (`+0.74 GiB`) |
| VRAM `nvidia-smi` tras carga (`used / free / total MiB`) | `18,800 / 3,815 / 23,034` | `18,788 / 3,827 / 23,034` |
| **KV-cache libre** | **`13.43 GiB`** (`232,106` tokens, `28.33x` @ 8K) | **`12.66 GiB`** (`202,069` tokens, `24.67x` @ 8K) |
| Latencia / velocidad `bs=1` | **`42.57 tok/s`** (`173` tok en `4.063 s`) | — |
| **Throughput batch `N=32`** (`list_lora_request_in_same_batch`) | **`415.49 tok/s`** (`2,832` tok en `6.816 s`) | **`375.22 tok/s`** (`2,610` tok en `6.956 s`, 2 LoRAs alternados; **`-9.7 %`**) |
| Cambio de logits verificado (paso 0, sin NaNs) | Referencia | `max_abs_logprob_diff`: `lora_a vs base = 9.8095` (`code`) / `1.3714` (`es`); `lora_b vs base = 6.7481` / `2.2218`; `lora_a vs lora_b = 4.3114` / `1.7255` |

*Nota de verificación sobre `any_output_token_changed` (`false` en la muestra de 32 tokens):* los dos adaptadores sintéticos usaron pesos suaves (`0.01 × 0.02`) sobre dos prompts deterministas (`HumanEval/0` copiando el bloque ```` ```python ```` con logprob base `-5e-6` vs `-12.63`, y MC `headqa_es` `'B'` con `-0.0565` vs `-3.31`), por lo que el token top-1 greedy coincidió mientras las probabilidades de candidatos secundarios se desplazaron hasta **`9.81` nats** (`-12.625` → `-2.815`) con `0` NaNs y separación limpia entre `lora_a` y `lora_b` bajo prefijo compartido.

**Veredicto `G-B-S0`:** **`full_gdn_lora`** — no hace falta recortar a `attn+MLP` ni abandonar **B1** hacia 8 servidores independientes (`B2-3`).

---

## 4. Bloque 3 — Control Obligatorio `B-virgin` (`Qwen3.5-4B` sin destilar)

Artefactos: [`gen_b_virgin_meta.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/gen_b_virgin_meta.json), [`score_gen_b_virgin.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_gen_b_virgin.json), [`score_gen_b_virgin_vs_1b.json`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/artifacts/score_gen_b_virgin_vs_1b.json)

### Ejecución operativa (`gen_pack.jsonl`, `2,195/2,195` ítems, `missing_predictions = 0`, `enable_thinking = False`)
- **Hardware / precisión:** 1× NVIDIA L4 (`$0.74/h`), `fp8`, `enable_prefix_caching=True`, `batch_size=256`.
- **Tokens:** `579,751` prompt tokens + `243,160` completion tokens.
- **Tiempos y throughput:** `load_s = 233.435 s`, `gen_s = 320.452 s` (**`758.80 tok/s` agregados**), `container_wall_s = 554.07 s` (`9.2 min`), coste estimado **`$0.1139`**.

### Comparativa por Suite: `Qwen4-35B [0]` vs. `Qwen4-20B K=144 [1b]` vs. `Qwen3.5-4B virgen [B-virgin]`

| Suite (`N`) | `35B [0]` (Techo) | `20B K=144 [1b]` (Opción A zero-shot) | `Qwen3.5-4B [B-virgin]` | Δ `B-virgin − 1b` | Margen al `35B` (`B-virgin − 0`) | McNemar `p` (`B-virgin` vs `1b` / vs `0`) |
|---|---:|---:|---:|---:|---:|---|
| **`humaneval`** (`164`) | `92.07 %` | `0.00 %` | **`84.15 %`** | **`+84.15 pp`** | `-7.92 pp` | `5.7e-42` / `0.0146` |
| **`mbpp`** (`257`) | `83.66 %` | `0.00 %` | **`71.21 %`** | **`+71.21 pp`** | `-12.45 pp` | `1.6e-55` / `5.6e-06` |
| **`medmcqa`** (`400`) | `56.75 %` | `56.00 %` | **`59.25 %`** | **`+3.25 pp`** | **`+2.50 pp`** | `0.312` / `0.471` |
| **`headqa_es`** (`400`) | `83.25 %` | `73.75 %` | **`78.50 %`** | **`+4.75 pp`** | `-4.75 pp` | `0.0586` / `0.0475` |
| **`mmlu_prox_es`** (`400`) | `49.50 %` | `47.50 %` | `40.50 %` | `-7.00 pp` | `-9.00 pp` | `0.0193` / `0.0011` |
| **`finqa`** (`300`) | `46.67 %` | `28.67 %` | `15.33 %` | `-13.34 pp` | **`-31.34 pp`** | `4.7e-06` / `1.5e-19` |
| **`macro_qa`** (`6` suites) | **`68.650 %`** | **`34.319 %`** | **`58.156 %`** | **`+23.837 pp`** *(IC95 `[+21.59, +26.06]`)* | **`-10.494 pp`** *(IC95 `[-12.76, -8.21]`)* | pareado `10k` boot |

*Escritura automática (`escritura`, `N=48`, sin juez LLM):* `B-virgin` logra `distinct_1 = 0.4063`, `distinct_2 = 0.8809`, `repetition_rate_4_mean = 0.0014`, `repetition_rate_4_max = 0.0125`, `loops_gt_02 = 0` (frente a `rep_4_max = 0.0976` en `35B [0]` y `0.1773` en `20B [1b]`).  
*Nota:* `benchmark_v2` (`226` ítems abiertos) figura con `benchmark_v2_pending_judge = true` en `score_gen.py` (`84/226` alcanzaron `max_tokens=1024` en `B-virgin`); los dominios `NUTRICION`, `DEPORTE` y `ESCRITURA` no forman parte de `macro_qa` de QA automatizado en `score_gen.py`.

### Comparativa por Dominio (desglose `by_domain_macro_qa` de `score_gen.py`)

| Dominio | Suites incluidas | `35B [0]` | `20B K=144 [1b]` | `B-virgin` | Δ pareado `B-virgin − 1b` [IC 95%] | Margen hasta `35B` (`B-virgin − 0`) [IC 95%] |
|---|---|---:|---:|---:|---:|---:|
| **`CODIFICACION`** | `humaneval, mbpp, mmlu_prox_es` | `74.519 %` | `17.391 %` | **`72.074 %`** | **`+54.683 pp`** `[+45.31, +64.07]` | **`-2.445 pp`** `[-10.16, +5.33]` |
| **`LONGEVIDAD`** | `headqa_es, medmcqa, mmlu_prox_es` | `65.175 %` | `59.005 %` | **`61.397 %`** | **`+2.391 pp`** `[-3.82, +8.46]` | **`-3.778 pp`** `[-9.88, +2.13]` |
| **`CIENCIA`** | `headqa_es, mmlu_prox_es` | `72.159 %` | `66.016 %` | `61.399 %` | `-4.616 pp` `[-10.41, +1.10]` | `-10.760 pp` `[-15.91, -5.47]` |
| **`LEGAL`** | `mmlu_prox_es` | `47.059 %` | `39.216 %` | `31.373 %` | `-7.843 pp` `[-23.53, +7.84]` | `-15.686 pp` `[-31.37, 0.00]` |
| **`FINANZAS`** | `finqa, mmlu_prox_es` | `45.763 %` | `36.763 %` | `27.293 %` | `-9.470 pp` `[-15.21, -3.76]` | **`-18.470 pp`** `[-24.07, -12.84]` |

### Hallazgo diagnóstico clave sobre por qué cae `B-virgin` en `FinQA` y `MMLU-ProX ES`
Inspeccionando los artefactos de salida (`gen_0.jsonl`, `gen_1b.jsonl`, `gen_b_virgin.jsonl`) bajo exactamente el mismo perfil `enable_thinking = False`:
- En **`FinQA`** (`300` ítems): `B-virgin` promedia **`5.56` tokens de salida** (`0/300` truncados por longitud) respondiendo directamente un número escueto (`'0.0694'`, `'13.9'`), mientras que **`35B [0]` promedia `44.77` tokens** y **`1b` promedia `56.83` tokens** escribiendo explícitamente la operación aritmética (`'$3,538 ÷ $50,962 ≈ 0.069'`). Sin pasos intermedios en la respuesta, un 4B falla el cálculo numérico directo.
- En **`MMLU-ProX ES`** (`400` ítems): `B-virgin` promedia **`2.00` tokens** (solo la letra final), frente a **`54.95` tokens** en `35B [0]` y **`13.29` tokens** en `1b`.

Esto explica tanto la caída de `-31.34 pp` en `FinQA` como por qué **`Qwen3.5-4B` destilado desde `Qwen4-35B` tiene un potencial de mejora inmediato**: simplemente transfiriendo las trazas breves de cálculo/razonamiento del `35B` (o activando trazas estructuradas CoT mediante LoRA destilado con KL + SFT) en `FINANZAS` y `MMLU-ProX ES`, sin necesidad de un modelo 20B en L40S.

---

## 5. Registro de Gasto Real en Modal (`ledger_b.jsonl`)

Archivo: [`ledger_b.jsonl`](file:///d:/qwen/AI-infra-study/b3_6_micro_llm_distill/ledger_b.jsonl)

| Entrada | Fase | GPU (`$/h`) | Wall container (s) | Estado | Notas | Coste (`$`) | Acumulado (`$`) |
|---|---|---|---:|---|---|---:|---:|
| 1 | `s0_b_probe` (run 1) | L4 (`0.74`) | `606.243` | `fail_use_B2_3` | Descarga HF 49s + `torch.compile` inicial + error de sonda `KeyError('code')` | `0.1246` | `0.1246` |
| 2 | `s0_b_probe` (run 2) | L4 (`0.74`) | `481.768` | **`full_gdn_lora`** | Pesos cacheados en `/vol/b3_6/`; base FP8+PC + Config 1 Multi-LoRA validados | `0.0990` | `0.2236` |
| 3 | `b_virgin_eval` | L4 (`0.74`) | `554.070` | **`ok`** | `2,195/2,195` ítems en FP8, `320.45 s` de inferencia (`758.8 tok/s`) | `0.1139` | **`0.3375`** |

---

## 6. Estado Final y Próxima Decisión (Parada Obligatoria Cumplida)

- **Aislamiento verificado:** Solo se crearon/modificaron archivos bajo `b3_6_micro_llm_distill/` y `/vol/b3_6/` en Modal; **no** se tocó `b3_5_qwen4_ladder/`, `infra/modal-train/`, `ledger.jsonl`, `gates.json`, `measurements.json` ni `.git`.
- **Siguiente paso recomendado cuando se apruebe Fase 2 (con los `$0.66` restantes o presupuesto dedicado):**
  1. Lanzar piloto de destilación **B1 (`Qwen3.5-4B` LoRA `r=32` `attn+GDN+MLP`)** en **2 dominios de contraste** elegidos empíricamente por estos resultados: **`FINANZAS`** (donde `35B` saca `+31.34 pp` en `FinQA` y el fallo de `B-virgin` por falta de CoT breve es clarísimo) y **`CODIFICACION`** (o **`LEGAL`/`CIENCIA`** si queremos atacar el mayor margen español de `MMLU-ProX ES`), aprovechando que el tokenizador coincide 100 % para incluir **Forward-KL Top-K** además de SFT con trazas del `35B`.
