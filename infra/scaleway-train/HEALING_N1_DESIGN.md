# Healing Nivel 1 de `Qwen4-9B-v2-BF16` — especificación técnica (solo diseño)

> **Estado: diseño. No se ha creado ningún recurso, no se ha gastado nada (0 EUR), no hay `terraform apply` ni instancias.**
> Cada cifra de este documento es una de tres cosas, y se marca así: **[medido]** (fichero de `artifacts/` o cabeceras del checkpoint),
> **[leído]** (código de `transformers 5.26.0` instalado, solo lectura) o **[estimación]** (fórmula con supuestos explícitos que el
> Gate 0 debe confirmar o desmentir). Reproducible: [`scripts/healing_budget.py`](../../b3_4_qwen4_9b_surgery/scripts/healing_budget.py)
> → [`artifacts/healing_n1_budget.json`](../../b3_4_qwen4_9b_surgery/artifacts/healing_n1_budget.json).

## 0. Resumen y decisión recomendada

| Pregunta | Respuesta |
| :-- | :-- |
| ¿Se puede entrenar (forward + backward) con el stack estándar? | **Sí, sin módulo custom del modelo** [leído + probado en CPU con un modelo diminuto]. Hacen falta tres piezas propias pequeñas: LoRA sobre los expertos fusionados, pérdida CE por trozos (vocab 248K) y un optimizador con pesos maestros fp32. Unsloth **no** es necesario ni recomendable (§2). |
| ¿GPU? | **1× H100 80 GB** (`H100-1-80G`). L40S cabe solo con micro-batch de 2.048 tokens y ~12 % de holgura [estimación]; cuesta por token casi lo mismo pero tarda ~2× más. L4 descartada. |
| ¿Qué se entrena? | **712 M parámetros (7,9 %)**: tabla PLE completa (151,8 M) + proyecciones/normas PLE + routers + hyper-connections (520 M enteros) y LoRA (192 M) sobre atención, DeltaNet, expertos compartidos y los 48 expertos. |
| ¿Cuánto cuesta la Tanda 1? | **≈ 5,5 € esperado, rango 3,5–7,9 €** (24 M tokens, 366 pasos de 65.536 tokens), con tope duro `max_eur = 8,5`. Abortar en el Gate 0 cuesta **≈ 0,55 €**; abortar en el paso 100, **≈ 1,8 €**. |
| ¿Está garantizado que sirva? | **No.** No hay ninguna medición que respalde una probabilidad de éxito. El techo medido de arreglar *solo* la tabla PLE es base8 15,73 (2,27×); el resto del hueco depende de cuánto recuperen los LoRA de experts una poda 256→48 que ya está hecha. Los criterios de aborto (§6) acotan la pérdida. |
| ¿Qué hay que aprobar? | **Nada todavía.** Antes hay que construir y probar en CPU (0 €) los entregables de §8; solo entonces se pide aprobar el gasto de la Tanda 1. |

## 1. Punto de partida (semilla limpia: `out/Qwen4-9B-v2-BF16`, intacto)

Todos [medido] con el arnés fp32 capa a capa (`eval_9b_local.py`; teacher `Qwen4-35B-A3B` base8 6,922 · all16 7,447):

| | PPL base8 | ratio vs teacher | all16 | EN (2 chunks) | ES | code | `<think>` |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Teacher 35B | 6,92 | 1,0× | 7,45 | 12,7 | 11,6 | 3,36 | 4,64 |
| v1 (softmax-mass) | 35,45 | 5,1× | 63,12 | 153,6 | 31,3 | 17,4 | 18,9 |
| **v2 (REAP-total, semilla)** | **20,77** | **3,0×** | **34,15** | 74,8 (5,9×) | 32,7 (2,8×) | 14,1 (4,2×) | 5,38 (1,16×) |
| v2 con PLE exacto del teacher (techo solo-PLE) | 15,73 | 2,27× | 25,53 | 54,5 | 26,8 | 8,33 | 5,04 |

Lo que se desprende y condiciona el diseño:

- `<think>` ya está casi recuperado; **EN es el dominio peor** (5,9× en base8, 7,0× en las 8 piezas EN extra: 56,2 frente a 8,0). La mezcla de datos de §5 pesa EN y ES por eso.
- El techo medido de la tabla PLE (15,73) es **inferior al objetivo** (17,3), pero no se puede alcanzar copiando filas: se probaron media, encogimiento, afilado y *gating* de los ~26 vectores del teacher que colisionan en cada slot, también con la norma restaurada ([`exp1_ple_variants.json`](../../b3_4_qwen4_9b_surgery/artifacts/exp1_ple_variants.json), [`exp1b_norm_variants.json`](../../b3_4_qwen4_9b_surgery/artifacts/exp1b_norm_variants.json)): ninguna mejora el top-1 (mejor 20,57 frente a 20,77). Por eso el healing **entrena** la tabla en vez de construirla.
- Gate de coherencia ([`v2_orchestrator.py`](../../b3_4_qwen4_9b_surgery/scripts/v2_orchestrator.py)): **PPL base8 ≤ 2,5× (≤ 17,30)**, batería Q4_K_M **≥ 7/12** y **≤ 2 bucles**. v2: 20,77 · 6/12 · 4 bucles → `COHERENT: false`.
- Sin teacher en la GPU: el 35B en BF16 son ~67 GB y no cabe junto al alumno. **Nivel 1 = entropía cruzada sobre texto abierto** (más una pérdida auxiliar de balanceo de routers). La destilación contra logits del 35B sería un Nivel 2 y no está planificada.

## 2. Compatibilidad de stack (comprobada en local, solo lectura y modelos diminutos)

Entorno local: `transformers 5.26.0`, `torch 2.14.1`, CPU. **No** están instalados `peft`, `unsloth`, `liger-kernel`, `flash-linear-attention`, `causal-conv1d`, `trl` ni `accelerate`; lo que dependa de ellos queda marcado como no verificado.

| Punto | Resultado | Evidencia | Qué hacer |
| :-- | :-- | :-- | :-- |
| ¿`transformers` trae el modelo? | **Sí**: `models/qwen4_moe` (`Qwen4MoeForCausalLM`, `supports_gradient_checkpointing = True`, SDPA) | [leído] `modeling_qwen4_moe.py` | Usar la clase oficial, sin código propio del modelo. |
| ¿Carga nuestro checkpoint? | **Sí**, el formato en disco coincide (expertos fusionados `gate_up_proj [48,1024,2048]` / `down_proj [48,2048,512]`; `ngram_embedding.shard_0.weight` se renombra con el `WeightConverter` de `conversion_mapping.py`) | [probado] modelo diminuto en el mismo layout: `from_pretrained` → 0 *missing*, 0 *unexpected*, 111/111 tensores idénticos bit a bit | El checkpoint real de 17 GB **no** se cargó en local (RAM); se carga en el Gate 0 con `device_map="cuda"`. |
| ¿Forward + backward? | **Sí** | [probado, CPU, fp32] pérdida finita y gradiente finito y no nulo en: tabla PLE, routers (`mlp.gate`), `experts.gate_up_proj`/`down_proj`, las 35 hyper-connections del modelo diminuto, `ple.key_proj`, `A_log`, `q_proj`, `lm_head`, `embed_tokens`. Idéntico con `gradient_checkpointing`, con `grouped_mm` y con `batched_mm` | — |
| Indexer QSA (`self_attn.indexer.*`, 13,1 M) | **Sin gradiente** (selección *top-k*, no diferenciable) | [probado] 3 parámetros sin `grad` | **Congelar.** Con `T ≤ 2.048 = indexer_budget` selecciona todo, así que la atención es densa como en la evaluación (256 tokens). |
| Expertos | Implementación por defecto `grouped_mm` (`config._experts_implementation`) | [probado en CPU] | En GPU requiere `torch._grouped_mm`: **verificar en Gate 0** (sm_90 es el caso soportado; en L40S/sm_89 no confirmado). Plan B: `eager` (bucle de 48 expertos × 40 capas, lento). |
| DeltaNet (30 capas) | Usa `fla.chunk_gated_delta_rule` y `causal_conv1d_fn`; sin ellos cae a PyTorch de referencia (el log lo avisa: «much slower») | [probado] ambos avisos de *fallback* en CPU | Instalar `flash-linear-attention` (Triton puro, sin compilar). `causal-conv1d` es **opcional** (compila CUDA; conv k=4 depthwise barata): si no hay *wheel* para el `torch` del contenedor, se usa el *fallback*. |
| Conv dilatada del PLE (`ple.conv1d`, dilación 3, 1 capa) | `causal_conv1d_fn(..., dilation=3)`: el kernel CUDA probablemente no la soporta y cae al *fallback* | [leído] `_short_conv`; **no verificado** | Medir en Gate 0; es una sola capa. |
| Empaquetado de secuencias | El modelo acepta `seq_idx` (n-gramas PLE reinician segmento), `cu_seq_lens_q` (DeltaNet) y máscara de atención con saltos de contador | [leído] líneas 573, 601, 841, 1213 | Gate 0 comprueba equivalencia: fila empaquetada vs documentos sueltos (coseno de logits ≥ 0,999). Si falla: un documento por fila rellenando con EOS. |
| Pérdida | `ForCausalLM.forward(labels=…)` materializa **todos** los logits: a 16.384 tokens son 8,1 GB en bf16 + 16,3 GB al subir a fp32 + otros 16,3 GB de gradiente | [leído] líneas 2548–2554 | **Evitar**: llamar a `model.model(...)` y calcular CE por trozos de 1.024 tokens con *checkpoint* (o `LigerFusedLinearCrossEntropyLoss`, no verificado). |
| Pérdida auxiliar de routers | `SparseMoeBlock` descarta los *router logits*; con `output_router_logits` no hay *aux loss* útil | [leído] líneas 728–747 | *Forward hooks* sobre `mlp.gate` (devuelve `router_logits`); coeficiente `router_aux_loss_coef = 0.001` de `config.json`. |
| LoRA sobre los 3D `experts.*_proj` | PEFT lo ofrece (`target_parameters`) solo en versiones recientes; **no verificado** aquí | — | **LoRA propio** (~60 líneas): `nn.Linear` envueltos para atención/DeltaNet/compartido y, para los expertos, `W_eff = W + einsum('eor,erh->eoh', B, A)·α/r` como parametrización. Prueba de fusión exacta en CPU antes de gastar. |
| Unsloth | Soporte de `qwen4_moe` **no verificable** sin descargar; su valor (QLoRA 4-bit, kernels propios) no aplica a un BF16 con arquitectura nueva | — | **No usar.** PyTorch + `transformers` + bucle propio. |
| Checkpoint `train()` y `use_cache` | `gradient_checkpointing_enable` está deprecado (aviso: usar `activation_checkpointing_enable`) | [probado] | `use_reentrant=False`, `use_cache=False`. |

## 3. Hardware y memoria

### 3.1 Presupuesto de VRAM (fórmulas en `healing_budget.py`)

Base: 8.999.892.096 parámetros [medido, cabeceras safetensors] = 16,76 GiB en BF16. Supuestos [estimación]: 20 B por parámetro entrenado (peso bf16 2 + maestro fp32 4 + grad bf16 2 + grad fp32 transitorio 4 + Adam m,v 8); 400 KiB/token de pico de recomputo por capa (MoE + DeltaNet/atención + HC); fragmentación 12 %; CE por trozos de 1.024 tokens (≈ 2,4 GiB).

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

Con 4.096 tokens la L40S se queda en 41,8 GiB (holgura 3,0 GiB < 8 %) y el cálculo la marca como «no cabe con margen». El Gate 0 sustituye estas estimaciones por `torch.cuda.max_memory_allocated()`.

### 3.2 L40S frente a H100

| | 1× L40S (`L40S-1-48G`) | 1× H100 (`H100-1-80G`, PCIe según el usuario) |
| :-- | --: | --: |
| Tarifa de referencia (`variables.tf`; **verificar en consola**) | 1,47 €/h | 2,73 €/h |
| BF16 denso / ancho de banda (ficha NVIDIA, verificar) | 362 TFLOPS / 864 GB/s | 756 TFLOPS / ~2 TB/s |
| FLOPs de entrenamiento por token [estimación] | 21,3 GFLOP | 21,3 GFLOP |
| tok/s con MFU 8 % / 11 % / 20 % (supuesto de planificación: 11 %) | 1.358 / 1.868 / 3.396 | 2.836 / 3.900 / 7.091 |
| 24 M tokens: horas | 4,9 / 3,6 / 2,0 | 2,4 / 1,7 / 0,9 |
| 24 M tokens: coste de cómputo | 7,2 / 5,3 / 2,9 € | 6,4 / 4,7 / 2,6 € |
| `torch._grouped_mm` | no confirmado en sm_89 | caso soportado |
| Veredicto | cabe justo, mismo €/token, el doble de tiempo expuesto a fallos | **elegida**: holgura de VRAM, micro-batch grande, más ancho de banda para las operaciones elementales de las HC |

El MFU del 8–20 % **no es una medición**: es un rango razonable para MoE + DeltaNet + HC con kernels de terceros. Los FLOPs salen de 3,29 B de parámetros activos por token (lm_head, DeltaNet, atención, expertos compartidos, 8/48 de los expertos, HC, PLE) y de `3 × forward` (forward + recomputo + dgrad) más `wgrad` de los parámetros entrenados enteros.

### 3.3 Plan anti-cuello de botella

1. **DeltaNet:** `flash-linear-attention` (`chunk_gated_delta_rule`, con *backward*) y, si hay *wheel* para el `torch` del contenedor, `causal-conv1d`. Sin `fla` la ruta PyTorch de referencia no es viable.
2. **Expertos:** `grouped_mm` (una GEMM agrupada por capa) en vez del bucle `eager`.
3. **Empaquetado:** filas de 2.048 tokens con documentos concatenados y separados por EOS (`<|endoftext|>`, id 248044), con `seq_idx`/`cu_seq_lens_q`/máscara de documento si el Gate 0 confirma la equivalencia. Cero relleno.
4. **CE por trozos** (1.024 tokens, recomputada en el *backward*) o Liger si se verifica; **nunca** `labels=` del modelo.
5. **Optimizador:** `torch.optim.AdamW(fused=True)` (`adamw_torch_fused`) sobre los pesos maestros fp32; el modelo sigue en BF16 puro (misma numérica que el arnés de evaluación).
6. **Checkpoint de activaciones por capa** (`use_reentrant=False`); si la H100 sobra memoria y el Gate 0 muestra GPU libre, se desactiva en las primeras N capas.
7. **Datos pre-tokenizados** (`uint32` en `memmap`, memoria *pinned*): la instancia no necesita red ni *workers*. Gate 0 compara paso con lote sintético frente a lote real (diferencia ≤ 10 %).
8. `torch.backends.cuda.matmul.allow_tf32 = True`; sin `torch.compile` en la Tanda 1 (enrutado dinámico de MoE).

## 4. Parámetros entrenables y tasas de aprendizaje

Conteos [medido, cabeceras safetensors; `healing_budget.py`]:

| Grupo | Parámetros | Modo | LR pico | Notas |
| :-- | --: | :-- | --: | :-- |
| **Tabla PLE** (`ple_embedding.ngram_embedding`, 1.185.792 × 128) | 151.781.376 | entero | **1e-3** | RMS por elemento 0,25 [medido]; Adam mueve ≤ 0,4 % del RMS por actualización. Sin *weight decay*. Las filas raras reciben pocas actualizaciones: se vigila la mejora por dominio |
| Proyecciones/normas/conv PLE (`key_proj`, `value_proj`, `norm_*`, `conv1d`) | 21.028.864 | entero | 3e-5 | co-adapta con la tabla |
| Routers (`mlp.gate`) + `shared_expert_gate` | 4.014.080 | entero | 2e-5 | + *aux loss* de balanceo 1e-3 |
| Hyper-connections (`*_hyper_connection.*`, `hyper_connection_mixer`, incl. `hc_norm`) | 343.023.616 | entero | 1e-5 | mezcla de las 4 corrientes: sensible, LR bajo |
| Normas de atención/DeltaNet (`q_norm`, `k_norm`, `linear_attn.norm`) | ≈ 9 K (no incluidas en el total) | entero | 1e-5 | |
| **LoRA atención** (q,k,v,o; 10 capas; r = 16) | 3.440.640 | LoRA | 2e-4 | |
| **LoRA DeltaNet** (`in_proj_qkv`, `in_proj_z`, `out_proj`; 30 capas; r = 16) | 10.813.440 | LoRA | 2e-4 | |
| **LoRA 48 expertos** (`gate_up` y `down`, rango 16 por experto; 40 capas) | 173.015.040 | LoRA | 2e-4 | 90.112 por experto y capa |
| LoRA expertos compartidos (40 capas, r = 16) | 4.915.200 | LoRA | 2e-4 | |
| **Total entrenable** | **712.032.256 (7,9 %)** | | | 519.847.936 enteros + 192.184.320 LoRA |
| Congelados | embed (508 M), `lm_head` (508 M), indexer QSA (13,1 M), `conv1d`/`A_log`/`dt_bias` de DeltaNet, expertos y atención base | — | — | `A_log`/`dt_bias` son frágiles |

- **Política:** AdamW `betas = (0.9, 0.99)`, `eps = 1e-8`, *warmup* de 20 pasos, coseno hasta el 10 % del pico, LoRA con `α = 32` (escala 2), B inicializada a 0. Recorte de gradiente **por grupo** (tabla PLE aparte del resto; norma 1,0) y registro de la norma de cada grupo.
- Lote global **65.536 tokens** (32 filas de 2.048); 366 pasos = 24,0 M tokens.
- **Todos los LR son puntos de partida sin respaldo experimental.** El Gate 0 hace 10 pasos con ellos y aborta si la pérdida sube; no hay presupuesto para barridos.
- **Palancas descartadas deliberadamente:** descongelar `embed`/`lm_head` (1 B de parámetros, riesgo de deriva del vocabulario y +12 GiB de estado), subir el rango de los expertos, KD contra el 35B.

## 5. Datos (0 € de API)

Mezcla abierta, pre-tokenizada **en local** con el tokenizador de Qwen4 y subida como `uint32` (≈ 100 MB). Mismos *loaders* y licencias que la calibración v2 ([`build_calib_v2.py`](../../b3_4_qwen4_9b_surgery/scripts/build_calib_v2.py): filtro `PERMISSIVE` para código, sin `the-stack-smol`), con semilla y *offsets* distintos.

| Dominio | Peso | Tokens | Fuentes (como en la calibración v2) |
| :-- | --: | --: | :-- |
| EN | 35 % | 8,4 M | `fineweb-edu`, `finemath`, `tulu-3-sft-mixture` |
| ES técnico/factual | 20 % | 4,8 M | `fineweb-2` (es), Wikipedia ES técnica |
| Código | 20 % | 4,8 M | `codeparrot-clean` (licencias permisivas), `CodeFeedback` |
| `<think>` | 20 % | 4,8 M | `OpenR1-Math-220k` |
| Chat | 5 % | 1,2 M | `ultrachat` con plantilla de chat |

- **Deduplicación estricta contra el held-out:** los 16 chunks (8 base + 8 EN extra) → *8-gramas* de palabras; se rechaza **todo** documento con solapamiento > 0 (umbral de la evaluación: 0,02). Además se excluyen los identificadores de problema de `OpenR1-Math` que alimentan los chunks `<think>` y el artículo de Wikipedia ES usado como held-out.
- Verificación obligatoria antes de subir: informe de solapamiento (debe ser 0), tokens por dominio y por fuente, y hash del fichero. Va a `data_heal/` (fuera de git).
- **Riesgo de licencia:** hay datos CC BY-SA (Wikipedia) y ODC-By (FineWeb). Los pesos resultantes se tratan como artefacto de investigación; no se publican sin revisar la compatibilidad (regla 8 de `AGENTS.md`).

## 6. Plan por tandas y criterios de parada

### 6.1 Gate 0 — humo de forward + backward y de rendimiento

Se ejecuta nada más arrancar el contenedor, con el mismo `train_command` que la Tanda 1 (un solo arranque, sin pagar otra hora de preparación; patrón de `README.md`).

- **Coste:** la ventana de cómputo del Gate 0 es **≤ 3 min ≈ 0,14 € a 2,73 €/h (< 0,15 €)**. El arranque previo (imagen, `pip install`, lectura de 17 GB del bucket) son ~6–8 min más ≈ 0,3–0,4 €, que se facturan igual. **Coste máximo si el Gate 0 aborta: ≈ 0,45–0,55 €.** *Si Scaleway factura por horas completas, un aborto costaría una hora (2,73 €)*: la granularidad hay que confirmarla en la consola antes del primer `-Up` (§7).

Comprobaciones, en orden, con aborto inmediato (`exit ≠ 0`; `set -e` corta la cadena):

| # | Prueba | Pasa si |
| :-- | :-- | :-- |
| 1 | `nvidia-smi`, `import fla`, `import causal_conv1d` (si está), `torch._grouped_mm` | SKU esperado; `fla` activo (sin aviso de *fallback* para `chunk_gated_delta_rule`) |
| 2 | **Equivalencia GPU frente a CPU:** cargar v2, evaluar los 16 chunks held-out en bf16 con los kernels reales | base8 = 20,77 ± 3 % y all16 = 34,15 ± 3 % [medido en CPU fp32]. Si no, el camino GPU no es fiable y no se entrena |
| 3 | **Kernels frente a referencia:** logits de 1 chunk con `fla`/`causal-conv1d` frente al *fallback* de PyTorch | coseno ≥ 0,999 |
| 4 | **Empaquetado:** fila con 3 documentos frente a cada documento suelto | coseno de logits ≥ 0,999 (si falla, un documento por fila) |
| 5 | **Forward + backward** con el micro-batch objetivo | sin NaN; gradiente finito y no nulo en cada grupo de §4 (indexer excluido) |
| 6 | **Memoria:** `max_memory_allocated` | ≤ 85 % de la VRAM y dentro de ±25 % de la estimación (55,5 GiB); si no, se reduce el micro-batch |
| 7 | **Rendimiento:** 5 pasos de calentamiento + 10 medidos con lote real | **≥ 2.500 tok/s** continúa; 2.000–2.500 continúa recortando los pasos; **< 2.000 aborta** (< 6 % de MFU). Utilización media de SM ≥ 70 % y lote real vs sintético ≤ 10 % |
| 8 | **Señal de aprendizaje:** 10 pasos reales con los LR de §4 | la pérdida del paso 10 ≤ la del paso 1 + 0,05 |
| 9 | **Guardar/restaurar** el estado entrenable | restaurado = original bit a bit |

El Gate 0 también fija el número de pasos: `S = min(366, ⌊0,95 × 130 min × 60 × tok/s ÷ 65.536⌋)`; el coseno del LR se reescala a `S`.

### 6.2 Tanda 1 — objetivo ~24 M tokens (≈ 5,5 €, ~2 h en H100)

| Concepto | Valor |
| :-- | :-- |
| Instancia | 1× `H100-1-80G`, `max_minutes = 170`, `max_eur = 8,5` (peor caso con facturación por minuto: 2,73 × 180/60 = 8,19 €) |
| Tokens / pasos | 24,0 M / 366 × 65.536 (recortable por el Gate 0) |
| Evaluación proxy | cada 25 pasos (1,6 M tokens): los 16 chunks held-out en bf16 en la propia GPU (< 20 s), por dominio y EN extra. **Es un proxy**: su sesgo frente al arnés fp32 se mide en la prueba 2 del Gate 0 |
| Checkpoints | solo pesos entrenables en bf16 (≈ 1,4 GB) cada 25 pasos y subida cada 5 min; estado completo de reanudación (maestros + Adam ≈ 8,6 GB) cada 100 pasos y al final |
| Salida que se descarga | **solo el estado entrenable (~1,4 GB)**, no el modelo fusionado (17 GB): con la red local a ~5,8 MB/s son 4 min frente a ~50 min. La fusión se hace en local (0 €) sobre v2 |
| Tiempo y coste esperados | arranque + Gate 0 ≈ 12 min · entrenamiento ≈ 102 min (MFU 11 %) · exportación ≈ 8 min → **≈ 122 min ≈ 5,5 €**. Con MFU 20 %: ≈ 76 min ≈ 3,5 €. Con MFU 8 %: 130 min de entrenamiento tope ≈ 150 min ≈ 6,8 € |

**Criterios de parada** (los evalúa el propio bucle sobre el proxy; el `train_command` termina limpio y sube lo que haya):

| Regla | Condición | Acción | Coste hasta ese punto |
| :-- | :-- | :-- | :-- |
| **Éxito anticipado** | base8 proxy ≤ 16,8 **y** all16 proxy ≤ 18,1 en 2 evaluaciones seguidas (el margen del 3 % cubre el sesgo GPU→CPU del gate 17,30 / 18,6) | parar, exportar | ≤ el coste del run |
| **Aborto del paso 100** (6,6 M tokens) | base8 proxy > 19,5 (< 6 % de mejora sobre 20,77) | parar, exportar, destruir | **≈ 1,8 €** |
| **Divergencia** | pérdida NaN/inf; pérdida > 1,5× la inicial durante 10 pasos; norma de gradiente de un grupo > 50× su mediana de 20 pasos | parar en el último checkpoint bueno | variable |
| **Empeoramiento** | base8 proxy peor que el mejor en > 5 % dos evaluaciones seguidas | parar y conservar el mejor | variable |
| **Sobreajuste** | EN extra sube mientras la pérdida de entrenamiento baja, 3 evaluaciones | parar y conservar el mejor | variable |
| **Meseta** | tras el paso 150, mejora < 1 % de base8 en 75 pasos y base8 > 17,30 | parar; decidir Tanda 2 | variable |
| **Presupuesto** | `max_minutes` o `max_eur` | el vigilante de la instancia sube y borra | tope duro |

### 6.3 Validación exacta posterior (en local, 0 €, autoritativa)

1. `scripts/merge_heal_n1.py` (a escribir): v2 + estado entrenable → **`out/Qwen4-9B-v3-BF16`** (directorio nuevo; v1 y v2 no se tocan), con los LoRA fusionados en los tensores fusionados de expertos. El redondeo a BF16 se mide, no se supone.
2. `eval_9b_local.py --skip-gen` en base8 y all16 (~21 min). **Gate: base8 ≤ 17,30** (2,5× de 6,922); se informa all16 (≤ 18,6).
3. `quantize_v2.py --src out/Qwen4-9B-v3-BF16 --tag v3` (necesita ≥ 20 GiB libres en `D:`; ahora ~70 GiB): puerta de normas 154/154, Q4_K_M.
4. `battery_v2.py` (12 prompts, voraz, detector de bucles): **≥ 7/12 y ≤ 2 bucles**. Referencias: v1 4/12 · 6, v2 6/12 · 4, preview IQ1_S 7/12 · 5.
5. `COHERENT = true` solo si pasan las tres puertas, calculadas por código sobre JSON medidos (no por juicio de un LLM).

### 6.4 Después de la Tanda 1

| Resultado | Decisión |
| :-- | :-- |
| Pasa las tres puertas | candidato v3; documentar y revisar licencias antes de publicar |
| base8 entre 17,3 y 19,0 y todavía mejorando | proponer Tanda 2 (continuar desde el checkpoint hasta ~48 M tokens, ≈ +5 €), con aprobación nueva |
| PPL pasa pero la batería no (bucles) | Tanda 2 con más peso en EN y chat; mirar los 4 prompts que bucleaban |
| base8 > 19,0 tras el paso 100 | cerrar la línea de healing Nivel 1; v2 queda como resultado final |

## 7. Salvaguardas y huecos de la infraestructura actual

Lo que **ya** cubre `infra/scaleway-train/` ([`README.md`](README.md)): tope de gasto en el plan, vigilante `max_minutes`, subida periódica, sin SSH, una sola tanda viva, `-Destroy` + `-Verify`. Lo que **falta** y hay que resolver antes de pedir aprobación (no se ha modificado nada):

1. **Granularidad de facturación.** El guard de `main.tf` calcula `tarifa × ceil((max_minutes + boot)/60)` (horas completas). Si la facturación es por minuto (premisa del usuario, **sin verificar**), el guard debe pasar a `tarifa × (max_minutes + boot)/60`; si no lo es, el aborto del Gate 0 cuesta una hora y el plan cambia. Se confirma en la consola.
2. **Pre-carga de v2.** Hay que dejar `out/Qwen4-9B-v2-BF16` (16,79 GiB) en el bucket **antes** de arrancar la GPU; `input_files` es solo para ficheros pequeños. Falta un subcomando `-Stage` (proyecto + bucket + subida) y asumir el almacenamiento de 17 GB (orden de céntimos al mes; verificar tarifa) hasta el `-Destroy`. La subida depende del ancho de banda de subida local (no medido; con ~5 MB/s serían ~1 h). Alternativa B: regenerar v2 en la instancia desde HF (descarga de ~68 GB a velocidad de centro de datos) a costa de minutos de GPU y de código nuevo.
3. **Contenedor y *wheels*.** El tag `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` de `variables.tf` es de plantilla y **no coincide con el `torch 2.14` con el que se probó** el modelo; hay que fijar un contenedor, un `torch` y versiones de `flash-linear-attention` y `causal-conv1d` verificadas (existencia de *wheel* para evitar compilar en la GPU facturada).
4. **Cuota y stock** de H100: `preflight.ps1` (una organización nueva tiene cuota 0).

## 8. Entregables previos, todos a 0 € (orden recomendado)

| # | Entregable | Prueba que lo valida (CPU, modelo diminuto) |
| :-- | :-- | :-- |
| 1 | `scripts/heal_n1_data.py` + `data_heal/` (corpus, dedup, metadatos) | solapamiento 0 con el held-out; conteos por dominio; hash |
| 2 | `train/heal_n1.py`: LoRA propio (lineales + expertos fusionados), CE por trozos, optimizador con maestros fp32, empaquetado, evaluación proxy, checkpoints, máquina de estados de parada | LoRA fusionado = LoRA sin fusionar (error < 1e-5); CE por trozos = CE de HF; paso del optimizador = AdamW fp32 de referencia; reanudación determinista; tests de la máquina de parada |
| 3 | `scripts/merge_heal_n1.py` (local) | fusión sobre un modelo diminuto reproduce los logits del modelo entrenado |
| 4 | Cambios de infraestructura de §7 (granularidad, `-Stage`, contenedor fijado) | `terraform validate` y `-Plan` sin credenciales |
| 5 | Verificación en consola: tarifas, facturación, cuota/stock | captura en el informe |

Con esto hecho, la petición de aprobación incluiría: coste esperado y tope, SKU, número de pasos, criterios de §6 y el coste máximo de abortar.

## 9. Lo que no se sabe

- **Probabilidad de éxito:** sin medición. El techo solo-PLE (15,73) es un límite superior de lo que *copiar* vectores daría; no hay estimación de lo que aportará el entrenamiento ni de si los LoRA de expertos compensan una poda del 81 % de los expertos.
- MFU real, memoria real, soporte de `grouped_mm` en la GPU elegida y comportamiento de los *kernels* con el PLE dilatado: **Gate 0**.
- Si 24 M tokens bastan para mover una tabla de 1,19 M filas: las filas raras recibirán pocas actualizaciones.
- La facturación por minuto y las tarifas vigentes.
- El efecto del redondeo BF16 al fusionar LoRA y el sesgo del proxy bf16 frente al arnés fp32.
