# Gemma 4 26B-A4B → MoE podado: blueprint de la Fase 0 (0 €) y estado de la Fase 1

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

### Lo que falta para poder lanzar la Tanda 0 (0 €, sin pedir GPU)

0. **Hecho:** la subida desde la instancia usa trozos de 64 MiB (`user_data.sh.tftpl`, test `tests/test_user_data_multipart.py`): ficheros de hasta ~62 GiB (el modelo podado BF16 de A pesa 16,76 GiB y el de B 12,44 GiB; ambos superan los 7,8 GiB que perdimos).
1. Perfil de familia `moe_gemma4` (`infra/scaleway-train/families/`), `bundle` y `tfvars` de la tanda, y `preflight_paid_moe26.py` (el preflight gratuito exigido por la convención 9). **No existe todavía**: por eso no hay comando de `-Up` válido.
2. Construir el corpus de calibración/healing (filtrado de licencia del código y held-out fijo) y subirlo al bucket de entrada.
3. Decidir cómo sale el resultado de la H100: **(a)** bajar el `Q4_K_M` (≈ 8,8 GiB) al portátil y subirlo a HF desde aquí (sin secretos en la instancia), o **(b)** inyectar en la instancia un token de HF de escritura de ámbito mínimo (solo el repo nuevo) como variable sensible y revocarlo después. **Recomendado (a)**.
4. Adaptar la caché/`mask-eval` si el healing ha de usar `experts_implementation` agrupada (decisión tras medir en la sonda).

## 6. Lo que NO se promete

- Ninguna cifra de calidad del 26B podado: todo lo medido es del modelo **dummy** (aleatorio). El KL del dummy sin entrenar (3,19 el profesor contra sí mismo por la cola del vocabulario; 3,48 podado) solo sirve para comprobar que las herramientas miden lo mismo.
- Que 64 o 48 expertos conserven el comportamiento: se decide con `mask-eval` sobre el 26B real (Tanda 0) y se confirma con una evaluación posterior al healing.
- Los costes y tiempos de la H100 son estimaciones declaradas (tarifa × tiempo); se sustituyen por las cifras de la Tanda 0.
