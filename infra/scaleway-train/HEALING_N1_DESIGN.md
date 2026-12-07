# Healing Nivel 1 de `Qwen4-9B-v2-BF16` — especificación técnica

> **Estado: EJECUTADO (2026-12-06/07).** Intento 1 de la Tanda 1 caído a los 154 s (kernels del Hub, ≈ 0,15 €); intento 2 completado con éxito: 200 pasos,
> 13,1 M tokens, 84 min en una H100, v3 `COHERENT: true`, **≈ 4,6 € en total**. Scaleway quedó a cero (bucket y proyecto purgados). Resultados: §11 y
> [`../../b3_4_qwen4_9b_surgery/README.md` §8](../../b3_4_qwen4_9b_surgery/README.md#8-v3-healing-nivel-1-done). El texto de las secciones 0–10 es el diseño previo a la ejecución.
> Cada cifra es una de tres cosas, y se marca así: **[medido]** (fichero de `artifacts/`, cabeceras del checkpoint o una corrida real
> anterior), **[leído]** (código de `transformers 5.26.0` o metadatos públicos consultados de solo lectura) o **[estimación]** (fórmula con
> supuestos explícitos que el Gate 0 debe confirmar o desmentir). Presupuesto reproducible:
> [`scripts/healing_budget.py`](../../b3_4_qwen4_9b_surgery/scripts/healing_budget.py) →
> [`artifacts/healing_n1_budget.json`](../../b3_4_qwen4_9b_surgery/artifacts/healing_n1_budget.json).

## 0. Resumen y decisión recomendada

| Pregunta | Respuesta |
| :-- | :-- |
| ¿Se puede entrenar (forward + backward) con el stack estándar? | **Sí, sin módulo custom del modelo** [leído + probado en CPU con un modelo diminuto]. Piezas propias (implementadas y probadas en [`train/`](../../b3_4_qwen4_9b_surgery/train/heal_lib.py)): LoRA sobre los expertos fusionados, CE por trozos (vocab 248K), optimizador con pesos maestros fp32 y criterios de parada. Unsloth **no** (§2). |
| ¿GPU? | **1× H100 80 GB** (`H100-1-80G`). L40S cabe solo con micro-batch de 2.048 tokens y ~12 % de holgura [estimación]; cuesta por token casi lo mismo y tarda ~2× más. L4 descartada. |
| ¿Qué se entrena? | **712 M parámetros (7,9 %)**: tabla PLE (151,8 M) + proyecciones/normas PLE + routers + hyper-connections (520 M enteros) y LoRA (192 M) sobre atención, DeltaNet, expertos compartidos y los 48 expertos. |
| ¿Cuánto cuesta la Tanda 1? | **≈ 5,5 € esperado** (rango 3,3–6,8 €; con el objetivo de 8.000 tok/s ≈ 3,0 €), **tope duro 8,36 €** (`max_eur = 8,5`), a la tarifa del catálogo de **2,8665 €/h** (0,047775 €/min). Abortar en el Gate 0 ≈ **0,5 €**; abortar en el paso 100 ≈ **2,0 €** (§9). |
| ¿Está garantizado que sirva? | **No.** Ninguna medición respalda una probabilidad de éxito. El techo medido de arreglar *solo* la tabla PLE es base8 15,73 (2,27×); el resto depende de cuánto recuperen los LoRA de expertos una poda 256→48 ya hecha. Los criterios de aborto (§6) acotan la pérdida. |
| ¿Qué falta para empezar? | Tu **OK explícito** a `-Stage` (crea proyecto + bucket y sube 16,9 GiB; sin GPU) y luego a `-Up`. Antes, **verificar en la consola**: tarifa, facturación por minuto y cuota/stock de H100 (§7). |

## 1. Punto de partida (semilla limpia: `out/Qwen4-9B-v2-BF16`, intacto)

Todos [medido] con el arnés fp32 capa a capa (`eval_9b_local.py`; teacher `Qwen4-35B-A3B` base8 6,922 · all16 7,447):

| | PPL base8 | ratio vs teacher | all16 | EN (2 chunks) | ES | code | `<think>` |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Teacher 35B | 6,92 | 1,0× | 7,45 | 12,7 | 11,6 | 3,36 | 4,64 |
| v1 (softmax-mass) | 35,45 | 5,1× | 63,12 | 153,6 | 31,3 | 17,4 | 18,9 |
| **v2 (REAP-total, semilla)** | **20,77** | **3,0×** | **34,15** | 74,8 (5,9×) | 32,7 (2,8×) | 14,1 (4,2×) | 5,38 (1,16×) |
| v2 con PLE exacto del teacher (techo solo-PLE) | 15,73 | 2,27× | 25,53 | 54,5 | 26,8 | 8,33 | 5,04 |

- `<think>` ya está casi recuperado; **EN es el dominio peor** (5,9× en base8, 7,0× en las 8 piezas EN extra: 56,2 frente a 8,0). Por eso la mezcla de §5 pesa EN y ES.
- El techo medido de la tabla PLE (15,73) es **inferior al objetivo** (17,3), pero no se alcanza copiando filas: media, encogimiento, afilado y *gating* de los ~26 vectores del teacher que colisionan en cada slot, también con la norma restaurada ([`exp1_ple_variants.json`](../../b3_4_qwen4_9b_surgery/artifacts/exp1_ple_variants.json), [`exp1b_norm_variants.json`](../../b3_4_qwen4_9b_surgery/artifacts/exp1b_norm_variants.json)), no mejoran el top-1 (mejor 20,57 frente a 20,77). Por eso el healing **entrena** la tabla.
- Gate de coherencia ([`v2_orchestrator.py`](../../b3_4_qwen4_9b_surgery/scripts/v2_orchestrator.py)): **PPL base8 ≤ 2,5× (≤ 17,30)**, batería Q4_K_M **≥ 7/12** y **≤ 2 bucles**. v2: 20,77 · 6/12 · 4 bucles → `COHERENT: false`.
- Sin teacher en la GPU (el 35B en BF16 son ~67 GB): **Nivel 1 = entropía cruzada sobre texto abierto** (más una pérdida auxiliar de balanceo de routers). La destilación contra logits del 35B sería un Nivel 2, no planificado.

## 2. Compatibilidad de stack (comprobada en local, solo lectura y modelos diminutos)

Entorno local: `transformers 5.26.0`, `torch 2.14.1`, CPU. **No** están instalados `peft`, `unsloth`, `liger-kernel`, `flash-linear-attention`, `causal-conv1d`, `trl` ni `accelerate`; lo que dependa de ellos queda marcado como no verificado.

| Punto | Resultado | Evidencia | Qué se hizo |
| :-- | :-- | :-- | :-- |
| ¿`transformers` trae el modelo? | **Sí**: `models/qwen4_moe` (`Qwen4MoeForCausalLM`, `supports_gradient_checkpointing = True`, SDPA) | [leído] `modeling_qwen4_moe.py` | Clase oficial, sin código propio del modelo. |
| ¿Carga nuestro checkpoint? | **Sí**, el formato coincide (expertos fusionados `gate_up_proj [48,1024,2048]` / `down_proj [48,2048,512]`; `ngram_embedding.shard_0.weight` se renombra con el `WeightConverter` de `conversion_mapping.py`) | [probado] modelo diminuto en el layout de v2: `from_pretrained` → 0 *missing*, 0 *unexpected*, 111/111 tensores idénticos. Repetido por `tests/test_heal_n1.py` (carga + fusión + recarga) | El checkpoint real de 17 GB no se cargó en local (RAM); se carga en el Gate 0. |
| ¿Forward + backward? | **Sí** | [probado, CPU] pérdida y gradiente finitos y no nulos en: tabla PLE, routers, `experts.gate_up_proj`/`down_proj`, hyper-connections, `ple.key_proj`, `A_log`, `q_proj`, `lm_head`, `embed_tokens`; igual con `gradient_checkpointing`, `grouped_mm` y `batched_mm` | Test `test_gradient_checkpointing_does_not_change_the_gradients`. |
| Indexer QSA (`self_attn.indexer.*`, 13,1 M) | **Sin gradiente** (selección *top-k*) | [probado] 3 parámetros sin `grad` | **Congelado.** Con `T ≤ 2.048 = indexer_budget` selecciona todo: atención densa como en la evaluación. |
| Expertos | Implementación por defecto `grouped_mm` | [probado en CPU] | En GPU requiere `torch._grouped_mm`: el Gate 0 lo exige (`env`). |
| DeltaNet (30 capas) | `fla.chunk_gated_delta_rule`; sin él cae a PyTorch de referencia («much slower») | [probado] aviso de *fallback* en CPU | **`flash-linear-attention==0.6.1`**: ya se instaló y corrió en una H100 PCIe de Scaleway en `b3_5` [medido, `env_freeze.txt`; el log no muestra *fallback* para `chunk_gated_delta_rule`]. El Gate 0 exige que importe. |
| `causal-conv1d` | **No se usa.** En PyPI solo hay *sdist* (1.7.0); sus ruedas precompiladas en GitHub llegan hasta **torch 2.10** y el contenedor es **torch 2.14.1**, sin `nvcc` | [leído] 80 ruedas de la 1.7.0: `torch2.6 … 2.10`, `cu11/12/13` | `transformers` usa el conv PyTorch de referencia (cuyo aviso aparece también en el log de `b3_5`); son 31 convs depthwise k=4. |
| Conv dilatada del PLE (dilación 3, 1 capa) | Siempre por el *fallback* (el kernel CUDA no soporta dilación) | [leído] `_short_conv` | Una sola capa. |
| Empaquetado | El modelo acepta `seq_idx`/`cu_seq_lens_q`/máscara por documento, pero **no se usan**: filas de 2.048 tokens con documentos separados por EOS (`<\|endoftext\|>` = 248044), sin máscara entre documentos (práctica estándar de preentrenamiento). Los n-gramas del PLE sí reinician en cada EOS | [leído] líneas 573, 601, 841, 1213; [medido en el diminuto] el 2.º documento de una fila empaquetada conserva coseno medio 0,98 con el mismo documento suelto | El Gate 0 **mide** esa fuga en el modelo real y la registra (informativa, no aborta). No hay modo de respaldo de «un documento por fila» en la Tanda 1. |
| Pérdida | `ForCausalLM.forward(labels=…)` materializa **todos** los logits: a 16.384 tokens son 8,1 GB en bf16 + 16,3 GB en fp32 + 16,3 GB de gradiente | [leído] líneas 2548–2554 | **`chunked_ce`**: se llama a `model.model(...)` y la CE se calcula por trozos de 1.024 tokens con *checkpoint*. Igual que la CE completa en valor y gradientes (test). |
| Pérdida auxiliar de routers | `SparseMoeBlock` descarta los *router logits* | [leído] líneas 728–747 | **`RouterAux`**: *hooks* sobre `mlp.gate`; Switch-loss sobre 2.048 tokens por micro-batch con la entrada **separada del grafo** (gradiente solo hacia el router, sin guardar activaciones grandes). Coeficiente `router_aux_loss_coef = 0.001` de `config.json`. El hook hace las **mismas operaciones** en el recomputo del checkpoint (si no, PyTorch detecta distinto número de tensores guardados: fallo encontrado y corregido con el humo en CPU). |
| LoRA sobre los 3D `experts.*_proj` | PEFT lo ofrece (`target_parameters`) solo en versiones recientes; no verificado aquí | — | **LoRA propio**: `LoRALinear` para atención/DeltaNet/compartido y `ExpertDelta` (parametrización) para los expertos: `W_eff = bf16(W + escala·B@A por experto)`. Es **exactamente** lo que fusiona `merge_heal_n1.py`: se entrena lo que se exporta. *Contrapartida:* un delta menor que medio ULP de BF16 no cambia el peso efectivo («zona muerta» al inicio, mientras B crece desde 0); la fusión puede usar redondeo estocástico (`--round stochastic`). |
| Unsloth | Soporte de `qwen4_moe` no verificable; su valor (QLoRA 4-bit, kernels propios) no aplica a un BF16 con arquitectura nueva | — | **No usar.** PyTorch + `transformers` + bucle propio. |
| Checkpoint de activaciones | `gradient_checkpointing_enable` está deprecado | [probado] | Se usa `activation_checkpointing_enable(use_reentrant=False)` con respaldo al antiguo; `use_cache=False`. |

## 3. Hardware y memoria

### 3.1 Presupuesto de VRAM (fórmulas en `healing_budget.py`)

Base: 8.999.892.096 parámetros [medido, cabeceras safetensors] = 16,76 GiB en BF16. Supuestos [estimación]: 20 B por parámetro entrenado (peso bf16 2 + maestro fp32 4 + grad bf16 2 + grad fp32 transitorio 4 + Adam m,v 8); 400 KiB/token de pico de recomputo por capa; fragmentación 12 %; CE por trozos de 1.024 tokens (≈ 2,4 GiB).

| GiB | **L40S 48 GB** (micro-batch 2.048 tok) | **H100 80 GB** (micro-batch 16.384 tok) |
| :-- | --: | --: |
| Base congelada BF16 | 15,80 | 15,80 |
| Estado de los 520 M entrenados enteros | 9,68 | 9,68 |
| Estado de los 192 M de LoRA | 3,58 | 3,58 |
| Activaciones en frontera de capa (`tokens × 8192 × 2 B × 40`) | 1,25 | 10,00 |
| Pico de recomputo de una capa | 0,78 | 6,25 |
| CE por trozos | 2,37 | 2,37 |
| Delta LoRA de los expertos de una capa (+ grads) | 0,84 | 0,84 |
| Contexto CUDA + fragmentación | 5,2 | 6,9 |
| **Total estimado / útil** | **39,5 / 44,8** (holgura 5,3) | **55,5 / 79,6** (holgura 24,1) |

La H100 PCIe de Scaleway reportó 81.559 MiB en `nvidia-smi` [medido, `b3_5`]. Con 4.096 tokens la L40S se queda en 41,8 GiB (holgura < 8 %: no cabe con margen). El Gate 0 sustituye estas estimaciones por `torch.cuda.max_memory_allocated()`.

### 3.2 L40S frente a H100 (tarifas del catálogo público de Scaleway, `fr-par-2`, leídas el 2026-12-06 en `b3_5`)

| | 1× L40S (`L40S-1-48G`) | 1× H100 (`H100-1-80G`, PCIe) |
| :-- | --: | --: |
| Tarifa (verificar en consola) | 0,024498 €/min = **1,4699 €/h** | 0,047775 €/min = **2,8665 €/h** |
| BF16 denso / ancho de banda (ficha NVIDIA, verificar) | 362 TFLOPS / 864 GB/s | 756 TFLOPS / ~2 TB/s |
| FLOPs de entrenamiento por token [estimación] | 21,3 GFLOP | 21,3 GFLOP |
| tok/s con MFU 8 % / 11 % / 20 % | 1.358 / 1.868 / 3.396 | 2.836 / 3.900 / 7.091 |
| 24 M tokens: horas | 4,9 / 3,6 / 2,0 | 2,4 / 1,7 / 0,9 |
| 24 M tokens: coste de cómputo | 7,2 / 5,3 / 2,9 € | 6,7 / 4,9 / 2,7 € |
| MFU necesario para **8.000 tok/s** / para el **suelo de 2.000 tok/s** | 47 % / 11,8 % | **22,6 %** / **5,6 %** |
| `torch._grouped_mm` | no confirmado en sm_89 | caso soportado |
| Veredicto | cabe justo, mismo €/token, el doble de tiempo expuesto | **elegida** |

**El objetivo de >8.000 tok/s** equivale a un 22,6 % de MFU en H100: **por encima del 8–20 % de la planificación** (que ya era optimista para MoE + DeltaNet + hyper-connections con kernels de terceros). No es una predicción: es un objetivo de ingeniería que el Gate 0 **mide e informa**, sin condicionar el aborto. El **suelo duro de aborto sigue en 2.000 tok/s** (5,6 % de MFU), y por debajo de 2.500 se recortan los pasos. A 8.000 tok/s las 24 M tokens se entrenarían en ~50 min (≈ 2,4 € de cómputo); a 3.900 tok/s, en ~103 min (≈ 4,9 €).

### 3.3 Contenedor, kernels y plan anti-cuello de botella

**Contenedor fijado por digest** (`infra/scaleway-train/variables.tf`): `pytorch/pytorch@sha256:1262abc8…`, es decir `2.14.1-cuda12.6-cudnn9-runtime` (amd64, Ubuntu 24.04, Python 3.12 del sistema, torch 2.14.1+cu126, triton 3.8.0; 3,97 GB; digest resuelto en Docker Hub el 2026-12-06). **Es el mismo que ya corrió en una H100 PCIe de Scaleway en `b3_5`** [medido: `results/run1/env_freeze.txt`, `gpu.txt`, `timings.jsonl`: arranque 17 s, entradas 23 s, imagen descargada a los 69 s].

**Dependencias exactas** ([`train/requirements.txt`](../../b3_4_qwen4_9b_surgery/train/requirements.txt)): `transformers==5.26.0`, `safetensors==0.8.0`, `numpy==2.5.3`, `flash-linear-attention==0.6.1` (rueda pura-Python `py3-none-any` en PyPI, arrastra `fla-core==0.6.1`, Triton, sin compilar). `torch` y `triton` vienen de la imagen y no se tocan. `run_heal.sh` comprueba `torch == 2.14.1+cu126`, instala, congela `env_freeze.txt` y exige que `fla` importe antes de entrenar.

1. **DeltaNet:** `fla` (Triton). **`causal-conv1d` descartado** (§2): sin rueda para torch 2.14 y sin `nvcc`.
2. **Expertos:** `grouped_mm` (una GEMM agrupada por capa) en vez del bucle `eager`; el Gate 0 comprueba `torch._grouped_mm`.
3. **Empaquetado:** filas de 2.048 tokens con EOS, sin relleno ni máscara entre documentos (§2).
4. **CE por trozos** (1.024 tokens, recomputada en el *backward*); **nunca** `labels=` del modelo.
5. **Optimizador:** `torch.optim.AdamW(fused=True)` (`adamw_torch_fused`) sobre los maestros fp32; el modelo sigue en BF16 puro (misma numérica que el arnés de evaluación).
6. **Checkpoint de activaciones por capa** (`use_reentrant=False`).
7. **Datos pre-tokenizados** (`uint32` en `memmap`): la instancia no necesita red para los datos. El Gate 0 compara el paso con lote real frente a sintético y lo registra.
8. `torch.backends.cuda.matmul.allow_tf32 = True`; sin `torch.compile` en la Tanda 1 (enrutado dinámico de MoE).

## 4. Parámetros entrenables y tasas de aprendizaje

Conteos [medido, cabeceras safetensors; `healing_budget.py`]; la política está en `LR_POLICY` de [`train/heal_lib.py`](../../b3_4_qwen4_9b_surgery/train/heal_lib.py) y los tests comprueban que los grupos son disjuntos y que cubren exactamente lo previsto:

| Grupo | Parámetros | Modo | LR pico | Razón |
| :-- | --: | :-- | --: | :-- |
| **`ple_table`** (`ple_embedding.ngram_embedding`, 1.185.792 × 128) | 151.781.376 | entero | **1e-3** | RMS por elemento 0,25 [medido]: Adam mueve ≤ 0,4 % del RMS por actualización. Las filas raras reciben pocas actualizaciones en 24 M tokens → LR alto, sin *weight decay* |
| **`lora`** (atención, DeltaNet, compartidos, 48 expertos; r = 16, α = 32) | 192.184.320 | LoRA | **2e-4** | B inicial 0 |
| `ple_proj` (`key_proj`, `value_proj`, `norm_*`, `conv1d` del PLE) | 21.028.864 | entero | 3e-5 | **Conservador**: lo leen *todos* los slots, también los que no se ven en 24 M tokens |
| `routers` (`mlp.gate`) + `shared_expert_gate` | 4.014.080 | entero | 2e-5 | **Conservador** (+ *aux loss* 1e-3) |
| `hc` (hyper-connections + `hc_norm` + mezclador) | 343.023.616 | entero | 1e-5 | **Conservador**: mezcla las 4 corrientes de todas las capas |
| `norms` (`q_norm`, `k_norm`, `linear_attn.norm`) | ≈ 9 K | entero | 1e-5 | |
| **Total entrenable** | **712.032.256 (7,9 %)** | | | 519.847.936 enteros + 192.184.320 LoRA |
| Congelados | embed (508 M), `lm_head` (508 M), indexer QSA (13,1 M), `conv1d`/`A_log`/`dt_bias` de DeltaNet, expertos y atención base | — | — | `A_log`/`dt_bias` son frágiles |

- **Reparto de LR:** la tabla PLE (≥ 10× los grupos conservadores) por un lado, el LoRA (> los conservadores, < la tabla) por otro, y `ple_proj`/`routers`/`hc`/`norms` a 1e-5…3e-5 para no desalinear los slots PLE no vistos.
- **AdamW** `betas = (0,9, 0,99)`, `eps = 1e-8`, *warmup* de 20 pasos, coseno hasta el 10 % del pico, LoRA con escala 2. Recorte de gradiente **por grupo** (norma 1,0) y norma de cada grupo registrada en `train_log.jsonl`.
- Lote global **65.536 tokens** (32 filas de 2.048; micro-batch de 8 filas = 16.384 tokens, 4 acumulaciones); **364 pasos = 23,9 M tokens = una sola pasada** del corpus (11.648 de las 11.678 filas).
- **Todos los LR son puntos de partida sin respaldo experimental.** El Gate 0 hace 10 pasos con el calendario real y aborta si la pérdida sube; no hay presupuesto para barridos (`--lr grupo=valor` los cambia).
- **Descartado deliberadamente:** descongelar `embed`/`lm_head` (1 B de parámetros, deriva del vocabulario y +12 GiB), subir el rango de los expertos, KD contra el 35B.

## 5. Datos (0 € de API) — construidos en local

[`scripts/heal_n1_data.py`](../../b3_4_qwen4_9b_surgery/scripts/heal_n1_data.py) → `data_heal/` (fuera de git). Mismos *loaders* y licencias que la calibración v2 (filtro `PERMISSIVE` para código; sin `the-stack-smol`), con semilla y piscina propias. OpenR1 y UltraChat se leen por **parquet** (API de ficheros del Hub), porque la API de filas de `datasets-server` devolvió 429 sostenido de CloudFront.

| Dominio | Peso | Tokens reales | Fuentes (documentos) |
| :-- | --: | --: | :-- |
| EN | 35,1 % | 8,40 M | `fineweb-edu` 5,00 M (4.343) · `finemath` 1,40 M (892) · `tulu-3-sft-mixture` 2,00 M (1.613) |
| ES técnico/factual | 19,7 % | 4,71 M | `fineweb-2` (es, filtro técnico) 4,60 M (3.742) · Wikipedia ES técnica 0,11 M (50: la búsqueda solo devolvió 50 artículos) |
| Código | 20,1 % | 4,80 M | `codeparrot-clean` (licencias permisivas) 2,40 M (1.288) · `CodeFeedback` 2,40 M (2.933) |
| `<think>` | 20,1 % | 4,81 M | `OpenR1-Math-220k` (747) |
| Chat | 5,0 % | 1,20 M | `ultrachat_200k` (1.260) |
| **Total** | 100 % | **23,92 M** = 11.678 filas × 2.048 | `train_ids.npy` 95,7 MB, sha256 `12f30717…`; 364 pasos × 32 filas = 11.648 filas = una pasada |

- **Deduplicación frente a los 16 chunks held-out** (palabras, 8-gramas): **cero** 8-gramas compartidos en las fuentes de texto plano (`fineweb-edu`, `finemath`, `tulu-3`, `fineweb-2`, Wikipedia, código: 0 coincidencias de forma natural). En las dos fuentes **renderizadas con la plantilla de chat** (`OpenR1`, `ultrachat`) un cero literal es **imposible**: la cabecera de la plantilla (`<|im_start|>system Reasoning effort is set to high.<|im_end|><|im_start|>user …`) y las frases comodin del razonamiento las comparte todo documento (medido: **0 de 998 documentos de OpenR1 y 0 de 321 de UltraChat** tienen cero; máximo 1,5 % en UltraChat). Se exige ≤ 2 % de los 8-gramas del documento (el umbral que ya usaba la evaluación) y, **en todas las fuentes**, que ningún chunk held-out quede cubierto más de un 5 % por un documento (un duplicado real cubriría ~100 %; máximo medido en OpenR1: 8,5 % sin esa guarda). **Es una desviación de «dedup estricta» que conviene que conozcas**; sin ella los dominios `<think>` y chat quedarían vacíos. Se excluyen además los `uuid` de OpenR1 de los chunks `<think>`.
- **Verificación independiente** (`heal_n1_data.py --verify`, sobre el flujo empaquetado, incluidas las ventanas que cruzan filas): **0 coincidencias de 32 tokens** (~24 palabras) con el held-out → `verification.pass = true`. Las ventanas de 16 tokens que sí coinciden son **12 distintas / 2.059 apariciones**: la cabecera de la plantilla de chat (1 ventana, 2.002 apariciones) y 11 idiomas ubicuos revisados a mano (`def __init__(self, *args, **kwargs): super().__init__(*args, **kwargs)`, una cadena aritmética `4 + 8 = 12 + …`); de 8 tokens, 74 ventanas distintas. Ningún pasaje copiado. `run.ps1 -Stage` **se niega a subir** un corpus sin `verification.pass = true`.
- **Riesgo de licencia:** hay datos CC BY-SA (Wikipedia) y ODC-By (FineWeb). Los pesos resultantes se tratan como artefacto de investigación; no se publican sin revisar la compatibilidad (regla 8 de `AGENTS.md`).

## 6. Plan por tandas y criterios de parada

### 6.1 Gate 0 — humo de forward + backward y de rendimiento

Va **encadenado en el mismo proceso** que el entrenamiento (`heal_n1.py train --with-gate0`, sin recargar los 17 GB y restaurando el estado inicial antes de entrenar). Un Gate 0 fallido sale con código 3 y **no entrena**. Usa micro-batches, no pasos con acumulación.

- **Coste:** la ventana de cómputo del Gate 0 es **≤ 3 min ≈ 0,14 € a 2,8665 €/h (< 0,15 €)**. Lo previo (arranque + imagen ≈ 1,2 min [medido en `b3_5`]; lectura de 17 GB del bucket, `pip` y carga del modelo ≈ 7–9 min [estimación]) se factura igual: **coste máximo si el Gate 0 aborta ≈ 0,5 €**. Si Scaleway facturase por horas completas, un aborto costaría una hora (2,87 €): confirmarlo en la consola (§7).

| # | Comprobación | Pasa si | Si no |
| :-- | :-- | :-- | :-- |
| 1 | `env`: `nvidia-smi`, `import fla`, `torch._grouped_mm` | GPU presente, `fla` importable, `_grouped_mm` presente | aborta |
| 2 | **Equivalencia GPU frente a CPU:** los 16 chunks held-out en bf16 con los kernels reales | base8 y all16 dentro de **±5 %**, cada chunk base dentro de **±10 %** de la CPU fp32 (`reference.json`: 20,769 · 34,151) | aborta (un fallo de kernel da > 20 %). **El cociente medido (sesgo) calibra los umbrales de éxito y de aborto del bucle** |
| 3 | **Fuga por empaquetado** (2.º documento detrás de otro en la misma fila) | — | **informativa** |
| 4 | **Forward + backward** con un micro-batch real (8 × 2.048) | pérdida finita; gradiente finito y no nulo en **cada grupo** de §4 | aborta |
| 5 | **Señal de aprendizaje:** 10 pasos de optimizador con el calendario real sobre el **mismo** micro-batch | pérdida del paso 10 ≤ la del paso 1 + 0,05 | aborta |
| 6 | **Rendimiento:** 5 micro-batches de calentamiento + 10 medidos con lote real; luego 5 con lote sintético | **≥ 2.500 tok/s** continúa · **2.000–2.500** continúa recortando los pasos · **< 2.000 aborta**. Se informa el objetivo de 8.000, la relación real/sintético (> 1,10 = limitado por datos) y la utilización de la GPU | aborta bajo 2.000 |
| 7 | **Memoria:** `max_memory_allocated` | ≤ 85 % de la VRAM y dentro de ±25 % de la estimación (55,5 GiB) | aborta |
| 8 | **Guardar/restaurar** el estado entrenable | restaurado = original bit a bit | aborta |

El Gate 0 también fija los pasos: `S = min(364, ⌊0,95 × ventana × tok/s ÷ 65.504⌋)` (65.504 = 32 × 2.047 posiciones predichas); el coseno del LR se reescala a `S`.

### 6.2 Tanda 1 — ~24 M tokens

| Concepto | Valor |
| :-- | :-- |
| Instancia | 1× `H100-1-80G`, `max_minutes = 165` (el vigilante de la instancia), `max_eur = 8,5`; peor caso por minuto = 2,8665 × (165 + 10) / 60 = **8,36 €** [medido con `terraform console`] |
| Ventana de entrenamiento | lo que quede hasta `MAX_MINUTES` menos 15 min de margen, con tope de **130 min** |
| Tokens / pasos | 23,9 M / 364 × 65.536 (recortable por el Gate 0) |
| Evaluación | **ligera cada 25 pasos** (los 8 chunks base) y **completa cada 100 pasos** (16 chunks, por dominio y EN extra) en la propia GPU (< 20 s). Es un **proxy** bf16: su sesgo frente al arnés fp32 se mide en el Gate 0 (#2) |
| Checkpoints | cada **100 pasos** (evaluación completa): `heal_state_best.safetensors` si mejora (solo tensores entrenados en bf16, ≈ 1,4 GB) y estado de reanudación (maestros + Adam, ≈ 8,6 GB) en `/opt/train/work`, **fuera de `out/`**, para que no se suba al bucket; al terminar, `heal_state_last` solo si es lo que se exporta. `*.part`/`*.tmp` no se suben |
| Qué se descarga | **solo el estado entrenable (~1,4 GB por fichero)**, no el modelo fusionado (17 GB): con la red local a ~5,8 MB/s son ~4 min frente a ~50 min. La fusión es local, sobre v2 |
| Registro | `train_log.jsonl` (pérdida, aux, tok/s, normas por grupo, memoria), `evals.jsonl`, `gate0.json`, `plan.json`, `final.json`, `env_freeze.txt` |

**Criterios de parada** (los evalúa el propio bucle sobre el proxy; el proceso termina limpio y sube lo que haya). Los umbrales de éxito, aborto y meseta se escalan por el sesgo GPU/CPU medido en el Gate 0:

| Regla | Condición | Acción | Coste hasta ese punto |
| :-- | :-- | :-- | :-- |
| **Éxito anticipado** | base8 ≤ 16,8 **y** all16 ≤ 18,1 (puerta × 0,97, × sesgo) en **2 evaluaciones completas** seguidas | parar, exportar el último | ≤ el coste del run |
| **Aborto del paso 100** (6,6 M tokens) | base8 > 19,5 × sesgo (mejora < 6 % sobre 20,77) | parar, exportar, destruir | **≈ 2,0 €** |
| **Divergencia** | pérdida no finita; pérdida > 1,5× la inicial durante 10 pasos; norma de gradiente de un grupo > 50× su mediana de 20 pasos | parar, exportar el mejor | variable |
| **Empeoramiento** | base8 > 1,05× el mejor en 2 evaluaciones seguidas | parar, exportar el mejor | variable |
| **Sobreajuste** | `en_extra` sube mientras la pérdida de entrenamiento baja, en **2 evaluaciones completas** seguidas | parar, exportar el mejor | variable |
| **Meseta** | tras el paso 150, mejora < 1 % de base8 en 75 pasos y todavía sobre la puerta | parar; decidir Tanda 2 | variable |
| **Presupuesto** | ventana de entrenamiento agotada o gasto estimado ≥ `--max-eur` (6,5 €) | parar, exportar el último | tope |
| **Vigilante** | `max_minutes` | la instancia sube y se borra | tope duro |

### 6.3 Validación exacta posterior (en local, 0 €, autoritativa)

1. [`scripts/merge_heal_n1.py`](../../b3_4_qwen4_9b_surgery/scripts/merge_heal_n1.py): v2 + estado entrenable → **`out/Qwen4-9B-v3-BF16`** (directorio nuevo; se niega a escribir sobre v1, v2 o la base). Suma en fp32 y redondea **una vez** (`nearest`, como el entrenamiento, o `stochastic`); los tensores sin cambios se copian bit a bit.
2. `eval_9b_local.py --skip-gen` en base8 y all16 (~21 min). **Gate: base8 ≤ 17,30**; se informa all16 (≤ 18,6).
3. `quantize_v2.py --src out/Qwen4-9B-v3-BF16 --tag v3` (≥ 20 GiB libres en `D:`; ahora ~72 GiB): puerta de normas 154/154, Q4_K_M.
4. `battery_v2.py`: **≥ 7/12 y ≤ 2 bucles**. Referencias: v1 4/12 · 6, v2 6/12 · 4, preview IQ1_S 7/12 · 5.
5. `COHERENT = true` solo si pasan las tres puertas, por código sobre JSON medidos.

**Paridad numérica de la fusión [medido en CPU, modelo diminuto, `tests/test_heal_n1.py`]:** en fp32 el modelo fusionado reproduce el entrenado (coseno mínimo de logits > 0,99999). En bf16, coseno mínimo **0,984** (`nearest`) y **0,984** (`stochastic`), frente a un **suelo de ruido de 0,968** que es lo que difiere el *mismo* modelo entrenado calculado en bf16 y en fp32: la fusión no añade más error que el propio bf16. Es un modelo diminuto con LoRA aleatorios exagerados: indica que el redondeo no es el problema, no cuánto valdrá en v2.

### 6.4 Después de la Tanda 1

| Resultado | Decisión |
| :-- | :-- |
| Pasa las tres puertas | candidato v3; documentar y revisar licencias antes de publicar |
| base8 entre 17,3 y 19,0 y todavía mejorando | proponer Tanda 2 (continuar desde el checkpoint hasta ~48 M tokens, ≈ +5 €; el estado de Adam no se sube, se reinicia), con aprobación nueva |
| PPL pasa pero la batería no (bucles) | Tanda 2 con más peso en EN y chat |
| base8 > 19,0 tras el paso 100 | cerrar la línea de healing Nivel 1; v2 queda como resultado final |

## 7. Infraestructura (`infra/scaleway-train`) — estado

| Hueco detectado | Estado |
| :-- | :-- |
| **Guard de coste por horas completas** | **Resuelto**: `main.tf` calcula `tarifa × ceil((max_minutes + arranque)/g) × g / 60` con `billing_granularity_minutes = 1` (por minuto) por defecto; `60` recupera el cálculo antiguo. Probado con `terraform console` (8,36 € por minuto; 8,60 € por horas). Evidencia de facturación por minuto: `b3_5` cobró 1,27 € por ~27 min. **Sigue siendo obligatorio verificarlo en la consola antes del primer `-Up`** (el script lo imprime) |
| **Tarifas** | Actualizadas al catálogo público leído en `b3_5` (H100 2,8665 €/h; antes 2,73) |
| **Pre-carga de v2** | **`run.ps1 -Stage`** (+ `-DryRun`): crea **solo** proyecto + bucket (`terraform -target`), sube v2 y el corpus con `aws s3 sync` (reanudable) y verifica ficheros y tamaños. Se niega si el directorio no tiene `v2_provenance.json` (no sube v1) o si el corpus no está verificado. `-Up` admite un `-Stage` previo en el state. **`-DryRun` probado** (sin credenciales ni red); la subida real **no** se ha ejecutado |
| **Contenedor y *wheels*** | **Resuelto**: imagen por digest + dependencias exactas (§3.3), con evidencia de una corrida real |
| Subida de 16,9 GiB | Tiempo **no medido** (tu ancho de banda de subida): a 20/50/100 Mbps serían ~113/45/23 min; el almacenamiento del bucket cuesta céntimos hasta el `-Destroy` |
| Cuota y stock de H100 | **Pendiente**: `preflight.ps1` necesita credenciales |
| `-Fetch` | Descarga logs/métricas y **solo el estado entrenable exportado** (`final.json` → `export`; sin él, el mejor o el último): ~1,4 GB, con comprobación de tamaño. `-Fetch -All` baja todo. El estado de reanudación no está en `out/` |
| `-Destroy` | **Siempre** destruye el cómputo (instancia, volúmenes, IP, IAM, bundle) y verifica por API 0 servidores / 0 volúmenes / 0 IPs. **Bucket + proyecto**: se destruyen solo si `final.json` está descargado con `rule = success\|completed`, `exit_code = 0` y el estado exportado en local; si algo falló o abortó (Gate 0, divergencia, aborto del paso 100, presupuesto, meseta…) se **conservan** (`input/` intacto: reintentar sin repetir los ~41 min). `-KeepBucket` / `-PurgeBucket` (con estado sin descargar exige `-Force`); `-ClearOut` vacía `out/` antes de reintentar. Probado en `tests/test_heal_n1.py` (13 casos) con costuras de prueba, sin llamar a Scaleway |

## 8. Entregables previos (§8 de la versión anterior) — hechos y verificados en CPU

| # | Entregable | Verificación |
| :-- | :-- | :-- |
| 1 | [`scripts/heal_n1_data.py`](../../b3_4_qwen4_9b_surgery/scripts/heal_n1_data.py) + `data_heal/` (corpus pre-tokenizado, dedup, `reference.json`) | Pruebas de `rolling_hashes`/`ngram_hits`/`pack_rows`/plan de mezcla; `--verify` sobre el corpus real (§5) |
| 2 | [`train/`](../../b3_4_qwen4_9b_surgery/train/heal_lib.py): `heal_lib.py` (LoRA, grupos/LR, `MasterAdamW`, CE por trozos, aux, parada), `heal_n1.py`, `gate0.py`, `tiny_model.py`, `run_heal.sh`, `requirements.txt` | LoRA = fusión explícita; CE por trozos = CE completa (valor y gradientes); `MasterAdamW` = AdamW fp32 de referencia; checkpoint de activaciones no cambia los gradientes; la pérdida baja sobre un lote; **reanudación determinista**; todas las reglas de parada; **humo CLI en CPU** (Gate 0 + 8 pasos + checkpoints) |
| 3 | [`scripts/merge_heal_n1.py`](../../b3_4_qwen4_9b_surgery/scripts/merge_heal_n1.py) | Paridad fp32/bf16 (§6.3); sin cambios en tensores no entrenados; recuento de tensores modificados; se niega a escribir sobre v1/v2 |
| 4 | `run.ps1 -Stage` + guard por minutos + `tandas/tanda1_heal.tfvars` | Análisis sintáctico; `-Stage -DryRun` con y sin corpus verificado y sin `v2_provenance.json`; `terraform validate`, `fmt`; `terraform console` del peor caso |

Todo ello en [`tests/test_heal_n1.py`](../../tests/test_heal_n1.py) (`python -m unittest tests.test_heal_n1 -v`).

## 9. Presupuesto revisado (H100 a 2,8665 €/h = 0,047775 €/min)

Tiempos: arranque + imagen **1,2 min [medido]**; lectura de 17 GB del bucket + `pip` + carga ≈ 7 min, Gate 0 ≤ 3 min, exportación ≈ 3 min **[estimación]**.

| Escenario | tok/s | Entrenamiento | Total | Coste |
| :-- | --: | --: | --: | --: |
| Objetivo (8.000 tok/s, MFU 22,6 %) | 8.000 | 50 min | 63 min | **≈ 3,0 €** |
| MFU 20 % | 7.091 | 56 min | 69 min | ≈ 3,3 € |
| **Planificación (MFU 11 %)** | 3.900 | 103 min | 116 min | **≈ 5,5 €** |
| MFU 8 % (recortado por la ventana de 130 min) | 2.836 | 130 min (≈ 320 pasos) | 143 min | ≈ 6,8 € |
| Aborto en el Gate 0 | — | — | ≈ 10 min | ≈ 0,5 € |
| Aborto en el paso 100 (6,6 M tokens a 3.900 tok/s) | 3.900 | 28 min | 42 min | ≈ 2,0 € |
| **Tope duro** (`max_minutes` 165 + 10 de arranque) | — | — | 175 min | **8,36 €** |
| + almacenamiento del bucket (17 GB) | — | — | — | céntimos hasta el `-Destroy` (verificar tarifa) |

## 10. Lo que no se sabe

- **Probabilidad de éxito:** sin medición. El techo solo-PLE (15,73) es un límite superior de lo que *copiar* vectores daría; no hay estimación de lo que aportará el entrenamiento ni de si los LoRA de expertos compensan una poda del 81 %.
- MFU real (¿se llega a 8.000 tok/s?), memoria real, `grouped_mm` en la GPU y el comportamiento de los kernels: **Gate 0**.
- Si 24 M tokens bastan para mover una tabla de 1,19 M filas (las filas raras recibirán pocas actualizaciones) y si la «zona muerta» del LoRA de expertos en bf16 retrasa el aprendizaje.
- La facturación por minuto, las tarifas vigentes, la cuota de H100 y el ancho de banda de subida.
- El sesgo del proxy bf16 frente al arnés fp32 (lo mide el Gate 0) y la fuga del empaquetado sin máscara en el modelo real.

## 11. Historial de intentos (medido)

| Intento | Qué pasó | Coste | Lección |
| :-- | :-- | --: | :-- |
| **Tanda 1, intento 1** (2026-12-06, 22:46 → 22:49) | La H100 arrancó (boot 27 s, entradas 78 s, imagen 123 s), `pip` instaló las versiones fijadas y `fla 0.6.1` importó. Falló a los **154 s** en `model.train()` **antes del Gate 0**: con el paquete `kernels` instalado `transformers` activa los kernels del Hub y, con `HF_HUB_OFFLINE=1`, no pudo descargar `kernels-community/fla`. La instancia se terminó sola (trap de salida); `-Fetch` + `-Destroy` dejaron **0 servidores, 0 volúmenes, 0 IPs** (apareció y se borró el volumen raíz huérfano) y el bucket conservado | **≈ 0,15 €** (≈ 3 min × 0,047775 €/min) | `heal_lib` fija `USE_HUB_KERNELS=NO` antes de importar `transformers` (también `run_heal.sh`) y falla si `use_kernels` está activo; el `fla` de pip se sigue usando (prioridad 2 del decorador). Reproducido en local con `kernels` instalado y offline: `use_kernels` pasaba de `True` a `False`. Probado también en la GTX 1050 (bf16, AdamW fusionado, Gate 0 en CUDA con el modelo diminuto) |
| **Tanda 1, intento 2** (2026-12-06 23:03 → 2026-12-07 00:36) | Gate 0 pasó entero (equivalencia GPU/CPU +0,5 %, 2.610 tok/s, memoria pico 44,8 GiB). Entrenó 200 pasos a 2.620 tok/s (≈ 6 % de MFU, por debajo del 8–20 % planificado y lejos del objetivo de 8.000 tok/s): proxy base8 20,87 → 13,38 (paso 25) → 10,79 (100) → 10,32 (200); all16 17,00 → 16,15. Regla `success` en el paso 200 (2 evaluaciones completas seguidas), exportación del último estado. Instancia terminada sola a las 00:36; `-Destroy -KeepBucket` y verificación por API (0/0/0) | **≈ 4,4 €** (92 min × 0,047775 €/min) | La tanda real (84 min de entrenamiento) quedó por debajo del esperado de 5,5 € porque la regla de éxito paró en el paso 200 de 295 planificados. El plan recortado por la ventana de 130 min a ese ritmo era de 295 pasos (19,3 M tokens). Evaluación local autoritativa del modelo fusionado: base8 10,30, all16 16,13; Q4_K_M 10/12 y 0 bucles. Reservas (`<think>` bajo el teacher, solape de distribución de fuentes) en el README §8.6 |
| **Cierre** (2026-12-07) | PPL OOD v3/v2 = 0,44 (EN 0,39 · ES 0,40 · código 0,55); 4/5 prompts instruct correctos y sin `<think>`. `-Destroy -PurgeBucket`: bucket, proyecto e IAM destruidos; 0 proyectos `aiinfra-*`, 0 aplicaciones IAM, 0 servidores en las 3 zonas | 0 € | El volumen raíz huérfano apareció en ambos intentos y `-Destroy` lo borró: el paso de volúmenes huérfanos era necesario |
