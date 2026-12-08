# Fase D · Gemma-4-26B-A4B → MoE podado: diseño (0 €, en streaming, sin código de entrenamiento)

Modelo: `google/gemma-4-26B-A4B` (Apache-2.0). Datos de esta página: `gemma4_26b_a4b_config.json` (el `config.json` del repo) y `gemma4_26b_a4b_tensor_shapes.json` (cabeceras de los 2 shards, 1.013 tensores, sin descargar pesos); cifras reproducibles con `python moe26_budget.py`.

## 1. Anatomía real (cabecera de safetensors, no suposiciones)

- 30 capas (5 de atención deslizante + 1 global, ×5), `hidden 2816`, 16 cabezas, KV 8 (global: 2 cabezas KV, `head_dim` 512; deslizante: 256, ventana 1024), `attention_k_eq_v = true` (las 5 capas globales no tienen `v_proj`: 25 `v_proj` en total), softcap final 30, `tie_word_embeddings`, **sin PLE ni KV compartido**.
- **Cada capa tiene a la vez un MLP denso y un bloque MoE** (`enable_moe_block`): MLP denso `2816→2112→2816` (0,535 B en total) en paralelo con 128 expertos de `moe_intermediate 704`, `top_k 8`. Normas extra por capa: `pre_feedforward_layernorm`, `pre_feedforward_layernorm_2`, `post_feedforward_layernorm`, `_1`, `_2`.
- **Los expertos NO son tensores sueltos**: `experts.gate_up_proj [128, 1408, 2816]` y `experts.down_proj [128, 2816, 704]` por capa (fusionados en 3D); el router es `router.proj [128, 2816]` + `router.scale [2816]` + `router.per_expert_scale [128]`. Podar = indexar la dimensión 0 de los dos tensores fusionados de expertos (`gate_up_proj`, `down_proj`) **y** de los dos del router que tienen un valor por experto (`router.proj`, `router.per_expert_scale`) con el mismo vector de índices, por capa; `router.scale [2816]` no se toca.
- Reparto de parámetros (texto): expertos 22,84 B · atención 1,11 B · embedding 0,74 B · MLP denso 0,54 B · router 0,011 B. **Un índice de experto en las 30 capas = 178,4 M parámetros.** Activos por token (top-8): 3,82 B. El encoder de visión (0,57 B) queda fuera del GGUF de texto.

## 2. Presupuesto por corte (de `moe26_budget.py`)

| Expertos conservados | Texto | BF16 | `PQ2_0`+embedding `Q6_K` (aprox.: todo menos el embedding a 2,125 bpw, normas incluidas) |
| --: | --: | --: | --: |
| 32 | 8,10 B | 15,1 GiB | 2,39 GiB |
| **40** | **9,53 B** | 17,8 GiB | 2,74 GiB |
| 48 | 10,96 B | 20,4 GiB | 3,09 GiB |

Aviso de honestidad: **ningún corte cabe entero en los 2 GiB de la GTX 1050** (ni 32 expertos a 2,39 GiB). La puerta física es otra: expertos en CPU (`-ot` de `llama.cpp`) y atención + MLP denso + embedding en GPU; hay que medirla, no estimarla. Esto no es un objetivo de entrega: el objetivo es el modelo podado + *healing* + cuantización posterior.

## 3. Streaming (disco `D:` y RAM de 16 GiB)

- Nunca se guarda el original (48,07 GiB en 2 shards). Se procesa **por capa** con lecturas por rango HTTP de safetensors: de cada capa se leen los 2 tensores fusionados de expertos (≈ 1,4 GiB en BF16: 761 M parámetros), el router, el MLP denso y la atención.
- Salida: el modelo podado en BF16 (17,8 GiB para 40 expertos) en `D:`, más las estadísticas por capa (JSON diminuto). Pico de disco estimado ≈ 20 GiB; **solo se lanza cuando `D:` tenga ≥ 40 GiB libres y la GPTQ del Qwen3.5-4B haya terminado** (hoy `D:` ≈ 36 GiB con la GPTQ del 4B en curso).
- RAM: una capa + estados ocultos de la calibración (32 k tokens × 2816 × 4 B ≈ 370 MB) caben de sobra. Sin solaparse con otros procesos de RAM alta.

## 4. Selección de expertos (reglas heredadas de Qwen4, que hay que verificar aquí antes de aplicarlas)

1. Contar **aciertos top-8** del router sobre la calibración (por capa, sobre el modelo original sin podar), **nunca masa softmax**. Opción REAP (activación × peso del router) como segundo criterio; se decide con una comparación medida en una capa, no a priori.
2. El router y las normas quedan intactos salvo el recorte de filas/índices.
3. Reponderación: `router.per_expert_scale` y la renormalización del top-k tras podar se leen de `transformers` (Gemma 4, `transformers 5.5.0.dev0`): **no se escribe código hasta leer el `modeling_gemma4` real** y fijar cómo se normalizan los pesos del top-k.
4. Calibración: la mezcla chat/código/razonamiento ya verificada para el Qwen (tokenizador 262k: hay que **re-tokenizar**, no reutilizar `DATA/` de Qwen).

### 4b. Lo que dice el `modeling_gemma4` real (leído en `transformers 5.26.0`, el instalado en `.venv`; líneas de `models/gemma4/modeling_gemma4.py`)

- **Router (`Gemma4TextRouter`, l. 1288):** `h = RMSNorm_sin_escala(x) * router.scale * hidden^-0,5`; `scores = router.proj(h)` `[tokens, 128]`; `probs = softmax(scores)` sobre **los 128**, en fp32; `top_k_weights, idx = topk(probs, 8)`; **`top_k_weights /= top_k_weights.sum(-1)`** (renormaliza SOLO entre los 8 elegidos); y por último `top_k_weights *= per_expert_scale[idx]`. Hay un solo paso de normalización, y es *después* de elegir.
- **Consecuencia para la poda (verificable en el forward de referencia, aún no ejecutado sobre el real):** la renormalización hace que el peso de cada experto elegido dependa solo de la razón entre los logits de los 8 elegidos; el denominador del softmax (la masa de los expertos podados) se cancela. Por tanto **no hay que reescalar nada** al borrar expertos: basta recortar la dimensión 0 de `router.proj`, de `router.per_expert_scale` y de los dos tensores fusionados con el mismo vector de índices. El daño de podar es solo cuál experto sustituye al ausente en el top-8 de cada token.
- **El router lee el estado ANTES de la norma del bloque feed-forward:** `residual` (la salida de la atención con su residual) entra al router; los expertos reciben `pre_feedforward_layernorm_2(residual)`; el MLP denso recibe `pre_feedforward_layernorm(residual)`. Salidas: `post_feedforward_layernorm_1(mlp)` + `post_feedforward_layernorm_2(experts)` → `post_feedforward_layernorm` → `+ residual`. Las estadísticas de expertos deben capturar **`residual` de cada capa**, no la salida de `pre_feedforward_layernorm`.
- **Expertos (`Gemma4TextExperts`, l. 1249):** `gate_up_proj [128, 2·704, 2816]` se parte con `chunk(2, dim=-1)` tras `linear` → **la primera mitad es `gate`, la segunda `up`**; salida `act(gate) * up` → `down_proj [128, 2816, 704]` → se multiplica por `top_k_weights[token, pos]` y se acumula con `index_add_`. El `expert_mask` tiene una clase extra (`num_experts + 1`) que se salta: un índice `== num_experts` significa «sin experto», no se debe confundir con un experto real tras podar.
- **Capa (`Gemma4TextDecoderLayer`, l. 1325):** el MLP denso y el MoE son **paralelos** y se suman antes de `post_feedforward_layernorm`; `layer_scalar` multiplica al final; el PLE solo aparece si `hidden_size_per_layer_input` (en el 26B-A4B no hay PLE: el bloque no se ejecuta).
- **Pendiente de verificar contra `llama.cpp` (no contra `transformers`):** que el grafo GGUF de `gemma4` con MoE aplique el mismo orden softmax → top-k → renormalizar → `per_expert_scale`; si el conversor o el grafo difieren, el modelo podado funcionaría en `transformers` y no en `llama.cpp`. Se lee el código del fork antes de exportar nada.
- **Qué NO se ha hecho:** no se ha cargado ningún peso del 26B; esto es lectura de código. La paridad de §5.2 sigue pendiente.

## 5. Gates (todos a 0 €)

1. Cabecera: reproducir `moe26_budget.py` (hecho) y fijar los nombres exactos de tensores de `transformers` (pendiente).
2. **Forward de referencia capa a capa en CPU** (MoE + MLP denso en paralelo + normas extra) con paridad contra `transformers` en una capa y en 64 tokens (coseno > 0,999) **antes de calcular ninguna estadística**.
3. Estadísticas de expertos en una capa → comprobar la distribución (¿colapsada o repartida?) y decidir el criterio.
4. Poda en streaming de las 30 capas → modelo BF16 podado cuya perplejidad en un trozo de WikiText-2 y cuyo duelo de 10 prompts se miden contra el original (no se afirma "sin pérdida" sin esa medición).
5. *Healing* (KL-QAT o destilación del profesor sin podar) es **GPU de pago y queda fuera de este programa** sin OK explícito.

## 6. Lo que NO se promete

- No se sabe todavía si 32/40 expertos conservan el comportamiento: en el Qwen4 (256→48) hizo falta *healing*. Aquí lo mismo se asume hasta medir.
- No hay datos de calidad de este modelo en este repo; cualquier cifra del temario sobre él debe salir de una medición en `artifacts/` (convención 8 de `AGENTS.md`).
