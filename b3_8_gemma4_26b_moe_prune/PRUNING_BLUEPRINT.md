# Gemma 4 26B-A4B → MoE podado: blueprint de la Fase 0 (0 €) y estado de la Fase 1

> **Estado (2026-12-10, CERRADO):** Tanda 0 (`moe_gemma4_t0`) completada operativamente (`rc=0`, 31 min, `1.141,7 tok/s`, `25,3 GiB`), **pero el profesor sin podar obtuvo PPL 9.686 en WikiText-2 (veredicto API `REJECT`) y `K37 Q4_0` dio PPL `26.226` en `wiki` / `14.485` en `mix` en `llama.cpp` CPU (`0 EUR`).** Experimento cerrado antes de gastar GPU en diagnóstico o Tanda 1 ([`README.md`](README.md), [`ESTADO_Y_PROMPT_MAESTRO.md`](ESTADO_Y_PROMPT_MAESTRO.md)).

Modelo: `google/gemma-4-26B-A4B-it` (Apache-2.0, sin acceso restringido, comprobado por API). Anatomía y tamaños reproducibles con `python phase0_anatomy.py` (`anatomy_26b_a4b.json`; solo lee
`config.json`, las cabeceras de los 2 shards por HTTP Range y las cabeceras de GGUF de referencia: **no se ha descargado ningún peso**). Convención de las tablas: **medido** = leído de una
cabecera o ejecutado; **calculado** = aritmética sobre formas medidas; **estimación** = supuesto declarado, a sustituir por la medición de la Tanda 0.

## 1. Anatomía (medida)

| | |
| :-- | :-- |
| Capas / patrón | 30 = 25 de atención deslizante (ventana 1024) + 5 globales (`attention_k_eq_v`: las globales no tienen `v_proj`) |
| Hidden / vocabulario | 2816 / 262.144, `tie_word_embeddings`, softcap final 30 |
| Atención | 16 cabezas, KV 8 (global: 2 cabezas KV, `head_dim` 512; deslizante: 256) |
| **MoE + MLP denso en paralelo** | cada capa tiene un MLP denso (`2816→2112→2816`) **y** 128 expertos de `moe_intermediate` 704, `top_k` 8. **No hay experto compartido en sentido estricto**: el MLP denso hace de tal |
| Expertos | tensores 3D fusionados: `experts.gate_up_proj [128, 1408, 2816]`, `experts.down_proj [128, 2816, 704]`; router `router.proj [128, 2816]`, `router.scale [2816]`, `router.per_expert_scale [128]` |
| PLE / KV compartido | **ninguno** (`hidden_size_per_layer_input = 0`, `num_kv_shared_layers = 0`): confirmado |
| Parámetros (B) | expertos 22,84 · atención 1,11 · embedding 0,74 · MLP denso 0,54 · router 0,011 → **texto 25,23 B**; **activos por token 3,82 B**; un índice de experto en las 30 capas = 178,4 M |
| `vision_tower` + `embed_vision` | 0,573 B = **1,07 GiB en BF16**, separable (no hay audio, `audio_config: null`) |

## 2. Cortes de expertos (tamaño: calculado sobre tensores reales)

BF16 = parámetros de texto × 2 B. Q4_K_M y Q3_K_M se calculan **tensor a tensor** sobre la tabla de tensores del GGUF estándar de `bartowski/google_gemma-4-26B-A4B-it-GGUF` (mezcla real de `Q4_K`/`Q6_K`
por tensor), escalando por K/128 los tensores que llevan dimensión de expertos. **Control:** la suma del corte 128 da 15,85 GiB frente a los 15,87 GiB del fichero real (Q4_K_M) y 12,11 frente a 12,13 (Q3_K_M).

| Expertos | % | Texto (B) | BF16 (GiB) | Q4_K_M (GiB) | Q3_K_M (GiB) | Activos/token | Veredicto |
| --: | --: | --: | --: | --: | --: | --: | :-- |
| 128 (control) | 100 | 25,23 | 47,00 | 15,85 | 12,11 | 3,82 B | referencia sin podar |
| 64 | 50 | 13,81 | 25,73 | 8,78 | 6,84 | 3,82 B | referencia de calidad (no elegido) |
| 48 | 37,5 | 10,96 | 20,41 | 7,02 | 5,53 | 3,82 B | mismo nº de expertos por capa que el Qwen4-9B (48), pero +22 % de parámetros |
| 40 | 31,25 | 9,53 | 17,75 | 6,14 | 4,87 | 3,82 B | +6 % de parámetros sobre el Qwen4-9B |
| **37** | 28,9 | **9,00** | **16,76** | **5,80** | 4,62 | 3,82 B | **VARIANTE A**: mismos 9,0 B totales y mismos 16,76 GiB BF16 que el Qwen4-9B |
| 32 | 25 | 8,10 | 15,10 | 5,25 | 4,21 | 3,82 B | cota inferior de referencia |
| **24** | **18,75** | **6,68** | **12,44** | **4,37** | 3,55 | 3,82 B | **VARIANTE B**: el mismo porcentaje de expertos que conservó el Qwen4 (48 de 256 = 18,75 %) |

Los activos por token **no cambian** (top-8 sigue siendo 8 expertos): la poda reduce tamaño y memoria, no el cómputo por token. Ningún corte cabe en los 2 GiB de la GTX 1050 (el menor, 32, pesa 5,25 GiB en
`Q4_K_M`); la ruta local sería expertos en CPU. La **calidad** del modelo podado es **desconocida** hasta medirla (§4): en el Qwen4 (256→48) hizo falta healing.

### Las dos variantes decididas (2026-12-09)

| | Qwen4-9B-A3B (real, en HF) | **A · 37 expertos** | **B · 24 expertos** |
| :-- | --: | --: | --: |
| Criterio de elección | 256 → 48 por capa | iguala los parámetros totales | iguala el % de expertos conservado |
| Expertos conservados | 48 de 256 (18,75 %) | 37 de 128 (28,9 %) | 24 de 128 (18,75 %) |
| Parámetros totales | 9,0 B | 9,00 B | 6,68 B |
| Activos por token | ≈ 3,97 B | 3,82 B | 3,82 B |
| BF16 | 16,76 GiB | 16,76 GiB | 12,44 GiB |
| Q4_K_M | 5,23 GiB | 5,80 GiB (+11 %) | 4,37 GiB (−16 %) |

El mínimo es 8 expertos (`top_k_experts = 8`: con menos el router no podría elegir 8 distintos; el código lo rechaza). Ambas variantes salen de **una sola** calibración (mismas estadísticas, un plan por K) y de una sola caché del profesor.
B es una poda muy agresiva (se quita el 81 % de los expertos): el healing puede no bastar; es un experimento, no una promesa. En el Qwen4 funcionó de 256 a 48, pero no hay dato que lo transfiera a Gemma.
Gemma E2B no tiene versión intermedia (preentrenada) publicada: regenerarla son horas de cómputo y se decidió no hacerla.

## 3. Compuerta de compatibilidad (solo lectura de código + pruebas con dummy): **VERDE**

| Comprobación | Resultado | Evidencia |
| :-- | :-- | :-- |
| `transformers` (5.26.0, el de la `.venv`) carga solo texto | `Gemma4ForCausalLM` existe; expertos fusionados 3D `[E, 2I, H]` y `[E, H, I]` | `moe_common.load_text_causal_lm` carga un checkpoint con el layout real |
| `forward + backward` con `num_experts` reducido | OK con 16 y con 8, gradientes finitos en todos los expertos | probado a mano y en `verify_offline.py` |
| Poda = indexar la dimensión 0 de 4 tensores por capa, **sin reescalar** | el modelo podado coincide con el original con los expertos podados enmascarados: **error máx. de logits 5,7e-6** (fp32) | `verify_offline.py` test 1 |
| `llama.cpp` oficial (commit `ca123ba` = binarios `bin-upstream`) convierte Gemma 4 MoE | `conversion/gemma.py` registra `Gemma4ForConditionalGeneration` **y** `Gemma4ForCausalLM`; lee `num_experts` de `hparams` (sin 128 fijo); pliega `per_expert_scale` en `ffn_down_exps.scale` | lectura del código + conversión real del dummy |
| Grafo de ejecución con `n_expert` reducido | `n_expert` sale de `gemma4.expert_count` del GGUF; las formas de `ffn_*_exps` se derivan de él (ni `src/models/gemma4.cpp` ni `llama-hparams` fijan 128; `LLAMA_MAX_EXPERTS` = 1024) | lectura de `prism-src` + carga real |
| Paridad **llama.cpp vs transformers** sobre el dummy podado | **coseno mín. 0,9999995, top-1 100 %**, dif. máx. de logits 2,5e-3 (GGUF F16 vs fp32) | `verify_offline.py` test 3 |
| Router y escala por experto tras `llama-quantize` | `ffn_gate_inp.weight` y `ffn_down_exps.scale` quedan en **F32**; los expertos pasan a `Q8_0` | `verify_offline.py` test 3 |
| Generación real con el binario oficial sobre el GGUF podado | `llama-cli -st`: rc 0, ~170 tok/s en CPU | `verify_offline.py` test 3 |

Matices honestos: (1) el `convert_hf_to_gguf.py` del **fork PrismML no tiene clase de Gemma 4**: la conversión se hace con el oficial (tarball de `ggml-org/llama.cpp` al commit `ca123ba`, ya extraído en
`.tmp/llama_upstream/`, que es gitignored). (2) La paridad se midió con el build PrismML (`dump_logits_gemma4`) porque es el único que tiene las cabeceras en el repo; con el binario oficial solo se
comprobó que carga y genera. (3) El dummy tiene `n_tokens ≤ sliding_window`: la máscara de ventana deslizante **no** se ejercita en la paridad. (4) Todo se probó con pesos aleatorios: demuestra tubería, formas y
semántica, **no calidad**. (5) `Q4_K_M` real exige `hidden` múltiplo de 256: el dummy (64) solo pudo cuantizarse a `Q8_0`; el 26B (2816 = 11 × 256) sí.

## 4. Flujo 100 % en la H100 (diseño; el código está en esta carpeta y probado con el dummy)

Orden y por qué: el profesor (26B sin podar, 47 GiB en BF16) y el alumno podado (+LoRA) **no caben juntos** en 80 GB, y la calibración debe ver el modelo original. Por eso: (1) con el original se calcula la
**caché top-k del profesor** y las **estadísticas de expertos**; (2) se poda en streaming (un tensor cada vez, RAM mínima) y se borra el original; (3) el alumno entrena leyendo la caché.

| Fase (`PHASE=`) | Qué hace | Script |
| :-- | :-- | :-- |
| `teacher` | descarga del 26B desde HF (a velocidad de datacenter), caché top-64 de logits del profesor, estadísticas REAP por capa/experto | `heal_gemma4_moe.py cache`, `calibrate_and_prune_gemma4_moe.py calibrate` |
| (decisión) | `mask-eval`: KL de **cada** plan (64/48/32 × `reap`/`count`/`mass`) con **un solo** modelo cargado y el router enmascarado (equivalente numéricamente a podar de verdad: dif. de KL 6e-8 en el dummy) | `calibrate_and_prune_gemma4_moe.py mask-eval` |
| `prune` | plan determinista + poda BF16 solo texto (`pruning_plan.json`, `pruning_report.json`) | `calibrate_and_prune_gemma4_moe.py plan/prune` |
| `probe` | barrido **ascendente** de `micro_rows` con *fail-fast*; mide tok/s y pico de VRAM | `run_gemma4_moe.sh` |
| `heal` | LoRA en expertos (por experto), atención y MLP denso + router y normas descongelados, KD sobre el top-k, `AdamW8bit`, puerta del minuto 2 con estado de Adam residente | `heal_gemma4_moe.py train` |
| `export` | fusión LoRA → checkpoint HF → `convert_hf_to_gguf.py` oficial (BF16) → `llama-quantize Q4_K_M` | `run_gemma4_moe.sh` |

Datos de calibración/healing (`calib_tokens.py`): web EN 30 % (`HuggingFaceFW/fineweb-edu`), ES 15 % (`HuggingFaceFW/fineweb-2`, `spa_Latn`), código 20 % (`codeparrot/github-code-clean`, filtrando
licencia permisiva), chat 20 % (`HuggingFaceTB/smoltalk`), razonamiento 15 % (`nvidia/OpenMathReasoning`); los 5 datasets **existen** en el Hub (comprobado por API, sin descargar datos). Plantilla real
de Gemma 4 vía `apply_chat_template`; guardia de IDs `1,2,98,100,101,105,106` contra el tokenizador; deduplicado por ventana de 32 tokens contra un held-out fijo. **Pendiente:** el filtrado de licencia de
código y la elección concreta del held-out se hacen al construir el corpus (0 €, antes de la Tanda 0).

### Presupuesto de memoria (calculado) — 1× H100 80 GB (79,6 GiB utilizables)

| Etapa | VRAM | Notas |
| :-- | --: | :-- |
| Calibración / caché del profesor | ≈ 47 GiB pesos + activaciones | quedan ≈ 30 GiB de margen; el `lm_head` se calcula por trozos de 256 tokens (268 MB) |
| Healing, K = 64 | ≈ 25,7 pesos + 0,96 (LoRA fp32) + 0,96 (grad) + 0,48 (`AdamW8bit`) + activaciones con *checkpoint* ≈ **30–34 GiB** | holgura para subir `micro_rows` |
| Healing, K = 48 | ≈ 20,4 + 0,73 + 0,73 + 0,37 ≈ **25–29 GiB** | |

Parámetros entrenables (rango 16, calculados de las formas reales): K=64 → 238 M (expertos) + 11,5 M (atención) + 7,1 M (MLP denso) = **256 M** + router 5,5 M; K=48 → 197 M; K=32 → 138 M.
**RAM del host:** la poda va tensor a tensor (< 3 GiB de pico) y la caché se lee con `mmap`; **no hay dato medido** de la RAM del SKU H100: se mide en la Tanda 0.
**Disco efímero** (el volumen por defecto es 150 GiB): original 48,1 GiB + caché (8 M tokens × 64 × 6 B ≈ 2,9 GiB) → poda K=64 (+25,7) = **pico ≈ 77 GiB**; se borra el original; fusión + GGUF BF16 + `Q4_K_M` ≈ 25,7 + 25,7 + 8,8
(≈ 60 GiB tras borrar el podado). Cabe en 150 GiB; con `disk_gb = 200` hay margen cómodo.

### Presupuesto de coste (estimación: tarifa × tiempo, **no** factura; H100-1-80G = 2,8665 €/h = 0,047775 €/min)

Lo medido en las tandas anteriores: arranque + imagen + entradas ≈ 3–3,5 min. **Lo que NO está medido** y condiciona todo: velocidad de descarga del 26B desde HF, y tok/s del forward/backward MoE con el
bucle por experto de `transformers` (la `Gemma4TextExperts` de producción usa implementaciones agrupadas; mis copias para estadísticas y LoRA usan el bucle eager). Por eso la Tanda 0 es una **sonda**.

| Tanda | Contenido | Tiempo (estimación) | Coste | Tope duro |
| :-- | :-- | --: | --: | --: |
| **0 · sonda** | descarga + calibración 1 M tokens + caché de 64 filas + `mask-eval` de planes (64, 48, 40, 37, 24 × `reap`/`count`) + poda de **ambas** variantes (A=37, B=24) + sonda de `micro_rows` + export de prueba | 50–80 min | **2,4–3,8 €** | 90 min = **4,30 €** |
| 1 · healing completo de A y B (solo si la 0 sale favorable) | caché del heal-set (8 M tokens, una vez) + 2 × (healing + fusión + `Q4_K_M`) | 2,2–3,6 h | 6,3–10,3 € | 4 h = **11,47 €** |

Si los tok/s medidos en la sonda quedan por debajo del suelo, el plan B ya está en el código: `--no-expert-lora` (solo atención + MLP denso + router + normas) y/o menos tokens de healing.

## 5. Estado de la Fase 1 (0 €, hecho)

`dummy_moe.py`, `moe_common.py`, `calibrate_and_prune_gemma4_moe.py`, `calib_tokens.py`, `heal_gemma4_moe.py`, `run_gemma4_moe.sh`, `verify_offline.py` (**`ALL PASSED`**, informe en `verify_offline_report.json`).
Lo heredado del fix del 4B está importado de `klqat_train.py` (`make_optimizer` con `AdamW8bit`, `startup_audit`, `rebuild_optimizer_after_gate`, `clip_group_norms`, `lr_factor`, códigos de salida) y lo
reescrito mantiene su semántica: puerta del minuto 2 con **estado de Adam residente** (paso 1 → `opt.step(lr=0)` → paso 2 → estado descartado y optimizador reconstruido, pesos intactos por checksum), reanudación
con comprobación del tipo de optimizador (**reanudar = continuo, diferencia 0,0**), `training_state/` limpio y fusión LoRA equivalente (error de logits 4,5e-6).

### Una sola instancia para todo (decisión 2026-12-09) y estado de la preparación (0 €, hecho)

Las dos variantes comparten el **mismo profesor congelado**, así que caben en una sola instancia H100 (`infra/scaleway-train/tandas/moe_gemma4_t0.tfvars`, runner `klqat/run_moe_gemma4.sh`): UNA descarga del 26B, UN pase del profesor
para la caché top-64 **y** las estadísticas REAP (el recorder solo se instala en las primeras 256 filas; el resto va con el forward nativo), `mask-eval` que elige el criterio (`reap`/`count`) por variante con una medición,
las dos podas, la sonda de `micro_rows` y un healing por variante cuya ventana sale del tiempo restante y de los tok/s **medidos**. La Tanda 0 (sonda) queda **incluida**: sus puertas abortan temprano si algo falla.

| | Dos tandas (0 sonda + 1 healing) | **Una instancia** |
| :-- | --: | --: |
| Descargas del 26B / pases del profesor | 2 / 2 | **1 / 1** |
| Arranques (imagen + pip + entradas) | 2 (~7 min) | **1** (~4 min más pip) |
| Coste si todo sale bien (estimación) | 8,7–14,1 € | **8,6–11,1 €** (tope duro 11,94 €) |
| Coste si falla una puerta pronto | 2,4–3,8 € | **~2–3,4 €** (el mismo: la sonda va dentro) |
| Punto de decisión humano entre sonda y healing | sí | no: lo sustituyen las puertas y la medición de tok/s |

Hecho y probado sin GPU de pago: corpus de calibración/healing (`build_moe_corpus.py`: corpus del E2B + 15 % español, `<bos>` en cada fila, 3.900 filas = 7,99 M tokens + 48 held-out, 0 solapes de 32 gramas), informe de etapa con el commit del 26B y el SHA-256
de cada shard (`stage_moe.py`), perfil de familia, bundle (importa en limpio), `preflight_paid_moe_gemma4.py` (**OK**, peor caso 11,94 €), `verify_outputs.ps1` (tamaños locales = remotos y 0 subidas multiparte pendientes **antes** de `-Destroy`),
subida desde la instancia con trozos de 64 MiB, y 17 tests (`tests/test_moe_infra.py`) + `verify_offline.py` ALL PASSED. `run.ps1 -Stage -DryRun` reconoce la familia (31 MiB a subir).

Riesgos que SOLO la H100 puede resolver: (1) tok/s del healing con mi bucle eager por experto (el LoRA por experto no usa la implementación agrupada de `transformers`); si salen muy bajos las variantes se **omiten** (`MIN_STEPS`) y el plan B manual es
`--no-expert-lora`; (2) velocidad de la descarga anónima de 48 GiB desde el Hub; (3) VRAM real (calculada 30–34 GiB, no medida). Los resultados se bajan con `-Fetch -All` y el Q4_K_M se cuantiza en local con el `llama-quantize` oficial (mismo commit).


## 6. Lo que NO se promete

- Ninguna cifra de calidad del 26B podado: todo lo medido es del modelo **dummy** (aleatorio). El KL del dummy sin entrenar (3,19 el profesor contra sí mismo por la cola del vocabulario; 3,48 podado) solo sirve para comprobar que las herramientas miden lo mismo.
- Que 64 o 48 expertos conserven el comportamiento: se decide con `mask-eval` sobre el 26B real (Tanda 0) y se confirma con una evaluación posterior al healing.
- Los costes y tiempos de la H100 son estimaciones declaradas (tarifa × tiempo); se sustituyen por las cifras de la Tanda 0.

## 7. Comparativa decidida (2026-12-09): A y B contra los Q4 oficiales de Gemma de tamaño equivalente y contra nuestro Qwen4-9B en Q4

Tamaños **reales** de los ficheros en el Hub (mayo de 2026: repos `google/gemma-4-*-it-qat-q4_0-gguf` y `Theunixroot/Qwen4-9B-A3B`):

| Modelo | Cuantización | GiB | Papel en la comparativa |
| :-- | :-- | --: | :-- |
| Gemma 4 E2B oficial | Q4_0 (QAT) | 3,12 | referencia pequeña (ya medida en este repo con otro protocolo) |
| Gemma 4 E4B oficial | Q4_0 (QAT) | 4,80 | equivalente en bytes a A en Q4_0 (≈ 4,9 GiB, estimación por proporción) y por encima de B |
| Qwen4-9B-A3B v3 (nuestro) | Q4_K_M | 5,23 | misma clase de parámetros que A (9,0 B) |
| Gemma 4 12B oficial | Q4_0 (QAT) | 6,50 | equivalente en bytes a A en Q4_K_M (5,80) por arriba |
| Gemma 4 26B-A4B oficial | Q4_0 (QAT) | 13,45 | el modelo **sin podar**: cota superior de lo que cuesta podar |
| **A · 37 expertos** | Q4_K_M / Q4_0 | 5,80 / ≈ 4,9 | |
| **B · 24 expertos** | Q4_K_M / Q4_0 | 4,37 / ≈ 3,7 | |

Cuidado con la comparación: los Q4_0 oficiales son **QAT** (entrenados para esa cuantización) y los nuestros son PTQ sobre el BF16 curado; cuantizaremos A y B también a **Q4_0** para comparar a igual formato, además de Q4_K_M (el de mejor calidad por byte).
Métricas: bits por byte (bpb) sobre un texto común (WikiText-2 test + el held-out de 48 filas decodificado, que incluye español, código y chat), porque Gemma y Qwen4 tienen tokenizadores distintos y la PPL no es comparable entre familias; entre modelos Gemma
(mismo tokenizador) también PPL y, donde haya referencia, KLD. Más la prueba cualitativa de 10 prompts y el tamaño. No se mide velocidad en la GTX 1050: ninguno cabe en 2 GiB y con expertos en CPU sería una medida distinta.
**Hueco de herramientas:** ningún `llama-perplexity` local carga Qwen4 (`bin-upstream` y `bin-prism` fallan con `unknown pre-tokenizer type: 'qwen4'`); `b3_4_qwen4_9b_surgery/bin-qwen4` (Windows, CPU) carga Qwen4 **y** Gemma 4, pero solo trae `llama-cli` y `llama-quantize`.
Hay que compilar un `llama-perplexity` reciente (CPU) y comprobar que carga las dos familias antes de medir nada.

### Referencias ya medidas (2026-12-09; WikiText-2 32 chunks y mezcla multilingüe 20 chunks, ctx 512, llama.cpp b13098 en CPU; bpb = log2(PPL) / bytes por token, aproximado)

| Modelo | Cuant. | GiB | wiki PPL | wiki bpb | mix PPL | mix bpb |
| :-- | :-- | --: | --: | --: | --: | --: |
| Gemma 4 E2B oficial | Q4_0 (QAT) | 3.12 | 40.92 ± 1.81 | 1.225 | 28.31 ± 1.65 | 1.163 |
| Gemma 4 E4B oficial | Q4_0 (QAT) | 4.80 | 27.08 ± 1.13 | 1.089 | 20.54 ± 1.16 | 1.051 |
| Qwen4-9B-A3B v3 (nuestro) | Q4_K_M | 5.23 | 17.32 ± 0.56 | 0.947 | 16.87 ± 0.76 | 0.946 |

A y B se medirán con exactamente este protocolo (`ppl_eval.py`). Pendiente de medir: Gemma 12B y 26B-A4B oficiales (no caben en los 7 GiB de RAM del Docker). Los ficheros `artifacts/ppl_*.json` llevan las cifras en bruto.

## 8. Cambio de plan (2026-12-09): DOS tandas, la poda va en la Tanda 0 y el trabajo offline va entre las dos

Decisión del usuario: la poda cuesta ~0,5 € de H100, así que se mete en la **Tanda 0** y se bajan los podados SIN entrenar; todo el trabajo sin GPU se hace offline entre la 0 y la 1. Esto sustituye al plan de «una sola instancia» de §4 (que seguía siendo válido como diseño) y mejora un punto: como el healing solo necesita el podado, la caché del profesor y el corpus, **la Tanda 1 no vuelve a descargar el 26B ni repasa el profesor**.

| | Tanda 0 (`moe_gemma4_t0`, PHASE=prune) | Offline (sin GPU) | Tanda 1 (`moe_gemma4_t1`, PHASE=heal) |
| :-- | :-- | :-- | :-- |
| Qué hace | descarga 26B + hash, UN pase del profesor (caché top-64 + estadísticas), planes, `mask-eval`, poda de A y B, sonda de velocidad | `-Fetch -All`, verificar, convertir a GGUF, cuantizar (Q4_K_M y Q4_0), medir con `ppl_eval.py` los **podados sin entrenar** contra E4B y Qwen4 | `promote_moe.ps1` (copia dentro del bucket), sonda corta, healing de A y B con la ventana repartida por tok/s medidos, fusión LoRA |
| Salidas | `K37/pruned`, `K24/pruned` (BF16), `cache/`, `plans/`, `mask_eval.json`, `plan_t1.json` | tabla «antes» | `K37/merged`, `K24/merged` (BF16), `K*/heal` (log, evals, `training_state`) |
| Coste (estimación, tarifa × tiempo) | 2,2–3,9 € · tope duro 120 min = **6,21 €** | 0 € | ≤ **10,51 €** (tope 210 min); se afina con `plan_t1.json` |
| Preflight | OK (bundle `bf3a876e5683`) | — | política y disco validados; se ejecuta completo tras la Tanda 0 |

Tras la Tanda 0: `-Fetch -All` → `verify_outputs.ps1` → `-Destroy -KeepBucket` (verificar 0 servidores/volúmenes/IPs por API). Antes de la Tanda 1 se ajustan en su `tfvars` `MICRO_SWEEP`, `STEPS_MAX` y `max_minutes` con las medidas reales.
Comparativa final: antes (podado sin entrenar) y después (curado) de A y B, contra E4B oficial, E2B oficial y Qwen4-9B v3, con `ppl_eval.py` (PPL en Gemma, bits por byte entre familias).

### Tanda 0: PPL y bits por byte del profesor y de los podados sin entrenar (añadido 2026-12-09)
Mientras el 26B está en memoria, el `mask-eval` mide además PPL y bits por byte del **profesor** y de **cada plan sin entrenar** (router enmascarado, equivalente numérico a podar) sobre WikiText-2 completo y la mezcla multilingüe (`bpb_eval.json`).
El evaluador PyTorch replica el esquema de `llama-perplexity` (bloques de 512, primer token sustituido por `<bos>`, solo la segunda mitad puntuada) y está validado contra el binario real sobre el mismo dummy: PPL 1.346.513 (llama.cpp) frente a 1.346.331 (PyTorch), diferencia 0,013 %, mismo recuento de tokens (22.017).
Es una etapa informativa dentro del `mask-eval`: si falla deja un `error` en el JSON y no aborta la tanda. Da el «techo» del 26B y el cociente podado/profesor (zero-training) que antes solo se podía estimar.
