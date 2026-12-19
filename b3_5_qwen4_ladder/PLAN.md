# B3.5 · Plan consolidado: escalera de ablación Qwen4 35B → 20B → 14B / 9B / 7B con LoRAs por dominio

> **Estado (2026-12-16): plan aprobado, sin ejecutar.** Ninguna cifra de este documento es un resultado: son umbrales
> preregistrados ([`gates.json`](gates.json)) y estimaciones de coste. Los resultados irán a `artifacts/` y a
> [`INFORME_RESULTADOS.md`](../INFORME_RESULTADOS.md) cuando existan (AGENTS.md §5.1).
> Plataformas cerradas: Cloudflare (gateway y web en `moe.theunixroot.dev`), Modal (crédito Starter, 30 $/mes) para
> entrenamiento y servido, vLLM general + SGLang para CODIFICACION/CIENCIA sujeto a G-B2.2, y el fork de llama.cpp para GGUF y paridad local.
> Ejecución de la Fase 0: agente local con la GTX 1050 y la CPU, según [`HANDOFF_LOCAL.md`](HANDOFF_LOCAL.md).

**Ya hecho en este commit (boilerplate, CPU pura, con tests en `tests/test_b3_5_ladder.py`):**
- `gates.json` preregistrado y su evaluador `ladder/gates.py`.
- `datasets_manifest.json` con la política de licencias (`ladder/manifest.py`).
- `ladder/ple_layout.py` (unidades de la PLE, comprobadas contra `extract_ple_v2.py`).
- `ladder/select_c5.py` (criterio C5).
- `ladder/paired_stats.py` (McNemar y bootstrap pareado).
- `ladder/splits.py` y `scripts/build_8domain_splits.py`.
- `ladder/text_metrics.py` y el protocolo de ESCRITURA en `eval/`.
- `ladder/ladder.py` (validación de `ablation_ladder.json`).
- `infra/modal-train/`.

**Conectado (tarea 4 de `HANDOFF_LOCAL.md`):** `extract_ple_v2.py --base --tau`, `e1_select_v2.py --k --alpha` (C5 cuando las
estadísticas traen `clean_syntax_backbone`), `stream_stats_v2.py --domains --calib-ids --calib-meta --stats-dir --minimap` y
`stream_surgery_bf16.py --k --keep-json --ple-base --ple-bin --ple-minimap`. Con los valores por defecto reproducen b3_4
(`tests/test_b3_5_b3_4_params.py` compara con el código anterior). **τ** = apariciones mínimas en `ple_corpus` de la fila teacher
ganadora para llenar un slot compacto; si no llega, el slot queda a cero (τ=1 es b3_4). Falta validarlo con los datos reales.


## Contexto

Plataformas **aprobadas y cerradas**; no se tocan ni ellas ni el alcance:

| Pieza | Decisión |
|---|---|
| Gateway y web | Cloudflare, en `moe.theunixroot.dev` |
| Entrenamiento y servido | Modal, con el crédito Starter de 30 $/mes. Si se acaba, se espera al mes siguiente |
| Motores | vLLM para lo general; SGLang para CODIFICACION y CIENCIA, sujeto al gate B2.2 **Actualizado 2026-12-16: SGLang cerrado por G-S0-sglang (no compila su atención de Qwen4 en L40S); todo con vLLM y G-B2.2 no se ejecuta. Ver README, «Decisiones cerradas por medición».** |
| GGUF y paridad local | Fork de llama.cpp |
| Datos | Repo + datasets públicos permisivos |
| Variantes | Todas |

Esta versión incorpora los **11 cambios metodológicos obligatorios** (tabla Antes → Después en la §9). `gates.json` (§3) se fija y se hace commit **antes** de escribir código de medición o lanzar nada en cloud.

**Base existente que se reutiliza:**
- **AI-infra-study `b3_4_qwen4_9b_surgery/`:**
  - Scripts: `stream_surgery_bf16.py`, `extract_ple_v2.py`, `stream_stats_v2.py`, `e1_select_v2.py`, `eval_9b_local.py`, `battery_v2.py`, `build_ood_split.py`, `quantize_v2.py`.
  - Healing: `train/heal_lib.py` (`LoRALinear`, `ExpertDelta`, `StopController`, `MasterAdamW`) y `train/tiny_model.py`.
  - Benchmark: `bench/layer_stream_lm.py`.
  - Modelo: el 9B v3 (K=48, control para la 3B).
- **AI-infra-study, resto:** `b2_2_vllm_vs_sglang/` (harness de B2.2), `infra/scaleway-train/preflight_paid_run.py` y el top-64 cacheado de `b3_8_gemma4_26b_moe_prune/heal_gemma4_moe.py` para el KL.
- **topology-moe-gateway:**
  - Motores: `src/engines/{experts,adapters,transport,failover}.ts` (multi-LoRA con el adaptador en `model`), `src/engine-policy.ts` y la tabla D1 `domain_adapters_registry`.
  - Sonda de LoRA: `scripts/probe-lora/make_probe_lora.py` (zero/noise).
- **llama.cpp (fork):** `conversion/qwen4exp.py`, `convert_lora_to_gguf.py` y `src/models/qwen4exp.cpp`.

**Unidades verificadas en el código:**
- `extract_ple_v2.py:103` `head_layout(base)` crea 16 primos ≥ `base`. Por tanto **`NEW_BASE` es la base por cabeza**: 74.000 → 1.185.514 filas (1.185.792 con relleno), unos 0,30 GB BF16.
- En `e1_select_v2.py:63`, `C3b` es `Σ_d REAP` sin normalizar.
- `K=48` y `NEW_BASE=74_000` están fijos en el código y pasan a ser argumentos de CLI.

## 1. Datos (Fase 0, 0 €)

**`datasets_manifest.json`:** id de HF, revisión fijada, licencia comprobada en la ficha, conjunto de destino y sha256.

**Política de licencias (cambio 10):**
- En los pesos que se publican solo entran **CC0, ODC-By, CC-BY-4.0, Apache-2.0 y MIT**.
- Fuera de cualquier entrenamiento: CC-BY-SA y NC.
  - Se elimina `wikimedia/wikipedia`.
  - `SINAI/ALIA-es-legal-administrative` (CC-BY-SA-4.0) queda **marcado como no apto para pesos publicados** y excluido.
  - Se audita también el `data_heal` de v3 y se quita la parte derivada de Wikipedia/WikiText (CC-BY-SA).
- Wikipedia y WikiText **solo** se usan en evaluación (OOD); no van a pesos.
- Sustituto legal en ES: legislación del BOE y EUR-Lex, comprobando antes su régimen de reutilización (art. 13 LPI y Decisión 2011/833/UE). Si no se puede confirmar, LEGAL ES se queda solo con los datos propios.

| Conjunto | Contenido | Tamaño |
|---|---|---|
| `ple_corpus` | Documentos planos: `fineweb-2` spa_Latn, `fineweb-edu`, `finepdfs`, `allenai/peS2o`, `financial-reports-sec`, más prosa de los 8 dominios | 8–15 M tokens |
| `router_cal` | 8 dominios equilibrados, **con trazas `<think>` explícitas** en CIENCIA, CODIFICACION y FINANZAS (OpenThoughts3, OpenR1-Math, OpenCodeReasoning), más un 15–20 % de `clean_syntax_backbone` | unos 500k tokens |
| `healing_train` | **60–70 % prosa** (la de `ple_corpus` y `data_heal` auditado) y **30–40 % instrucciones y CoT `<think>`**: OpenThoughts3, OpenR1-Math, OpenCodeReasoning, tulu-3, Aya y Q&A/CoT destilados del propio 35B (cambio 4) | 15–20 M tokens |
| `lora_train_d` | **Solo pares instrucción/QA/CoT** (cambio 8): datos propios ES, subconjuntos de Aya, oasst2, MedExpQA y casimedicos-exp filtrados por dominio, y Q&A sintéticos que el 35B extrae de los documentos planos. Los documentos planos no entran aquí | ≤ 2 M tokens por dominio |
| `eval_holdout` | benchmark-v2 (226), HEAD-QA, MedMCQA, PubMedQA, FinQA, LegalBench (sin tareas NC), HumanEval, MBPP, MMLU-ProX / Global-MMLU ES, GPQA-diamond (acceso restringido, no se republica) y OOD de `build_ood_split.py`. **ESCRITURA:** 48 prompts fijos (24 ES + 24 EN) | — |

**Reglas de `lora_train_d` (cambio 8):**
- **Tope duro de ≤ 3 épocas** sobre los datos propios en ES (`synthetic-pilot-a`, `domain-facts`, `fact-answers` filtradas contra los 409 hechos verificados).
- La mitad ES se completa con subconjuntos públicos filtrados por dominio (lexicón de `src/routing-keywords.ts` más bge-m3 en local). Si no llega, se acepta un **balance asimétrico (p. ej. 35/65 ES/EN)** en vez de repetir datos.

**Splits:**
- `scripts/build_8domain_splits.py` reserva primero el hold-out, por familia o documento.
- Tests: intersección de sha256 vacía, 0 ventanas de 32 tokens compartidas con entrenamiento y `npm run check:contamination` del gateway.

## 2. Protocolo de evaluación unificado (cambio 6)

Cada peldaño se mide igual. Todo va a `ablation_ladder.json`, con tres columnas separadas.

| Carril | Precisión y motor | Métricas | Peldaños |
|---|---|---|---|
| **Analítico** | BF16, CPU / 1050 (`eval_9b_local.py`, `layer_stream`), 0 € | PPL, **KL(35B ‖ peldaño)** por dominio e idioma sobre `eval_holdout` (logits top-64 del 35B cacheados una vez) y GPQA-MC | Los 8: 0, 0+, 1a, 1b, 1c, 2, 3A y 3B (y el control) |
| **Generativo** | **FP8 online (`--quantization fp8`) en vLLM**, imagen fijada por digest, el mismo muestreo en todos. L40S para ≤ 20B y H200 para el 35B (mismo motor y cuantización) | GPQA-CoT, HumanEval, MBPP, QA generativo y ESCRITURA | 0, 1b, 1c, 2, 0+, 3A, 3B y control |
| **Delta Q4** | GGUF Q4_K_M en llama.cpp, CPU / 1050, 0 € | PPL y KL frente al BF16 del mismo peldaño | Los que se publican |

**Estadística:**
- **Macro-QA** = media con el mismo peso de HEAD-QA, MedMCQA, FinQA, LegalBench, HumanEval/MBPP, MMLU-ProX y benchmark-v2.
- Comparaciones: **McNemar** por benchmark y **bootstrap pareado por ítem**, 10k remuestreos, IC95.
- **GPQA es solo diagnóstico.** Con 198 ítems, el error estándar es de unos 2,5–3,5 puntos.

**ESCRITURA:**
- Juez ciego pareado en ambos órdenes: `@cf/openai/gpt-oss-120b` en el tramo gratuito de Workers AI, de otra familia que Qwen.
- Métricas automáticas: distinct-1/2 y tasa de repetición de n-gramas.

## 3. `gates.json` (preregistrado; commit antes de cualquier medición)

| Gate | Cuándo | Regla |
|---|---|---|
| **G0 cordura** | Fase 0 | PPL base8 del 35B en [6,5; 7,5] con el harness de b3_4 (medido 6,92). Si no, **se para**: es la lección del teacher roto en B3.8 |
| **G-PLE** | Fase 0 | Elegir el mínimo `(B_c, τ)` cuyo KL de 1a quede a ≤ 10 % del mejor medido, con desempate por tamaño. Además, BF16 ≤ 6,14 GB para que quepa en la L40S |
| **G-K** | Fase 0 | K=128 salvo que KL(128) > 1,15 × KL(144) o que el IC95 de Δmacro-MC(128 − 144) quede entero por debajo de 0. Macro-MC es el carril analítico: log-probabilidad sobre 300 ítems fijos de HEAD-QA, MedMCQA y MMLU-ProX, en BF16 y a 0 € |
| **G-1c disparo** | Mes 1 | **No curar** si KL(1b) ≤ 2 × KL(1a) **y** el límite inferior del IC95 de Δmacro-QA(1b − 0) es ≥ −2 puntos. En otro caso, curar. GPQA no dispara |
| **G-1c aceptación** | Mes 1 | KL(1c) < KL(1b); Δmacro-QA(1c − 1b) con estimación puntual ≥ 0 y límite inferior del IC95 ≥ −1; battery ≥ la de 1b; bucles ≤ los de 1b. Si falla, el tronco es 1b |
| **G-S0-probe** | Mes 1 | Por motor y por clase de módulo (atención, `*_exps`, `mlp.gate`): con adaptadores sintéticos, `base = zero ≠ noise`. Además, la PLE compacta carga y la VRAM en FP8 deja ≥ 8 GB de KV en la L40S. Si `mlp.gate` no se aplica en servido, el Paso 2 se entrena sin `mlp.gate` |
| **G-2** | Mes 2 | Candidato a producción si el límite inferior del IC95 de Δmacro-QA_d(2 − 0) es ≥ −2 y Δ(2 − 0+) ≥ −3 puntos en cada dominio |
| **G-B2.2** | Mes 2 | SGLang se queda en CODIFICACION/CIENCIA si mejora el TTFT p50 ≥ 15 % frente a vLLM (`--prefix-match-unit`) **en el régimen de longitud de prefijo real del gateway**, con tráfico multi-LoRA intercalado. Se informan los dos regímenes, < 1088 y > 1088 |
| **G-3A** | Mes 4 | Se acepta el 14B si retiene ≥ 95 % del macro-QA de 20B + LoRA_d (pareado). Si no, la rama se cierra y se documenta |
| **G-3B Go/No-Go** | Mes 4 | Go si **en los dos pilotos** el 9B_d supera al **control b3_4 + LoRA_d** (límite inferior del IC95 de Δmacro-QA_d > 0) **y** retiene ≥ 90 % del macro-QA_d de 20B + LoRA_d. K=32 solo con Go y retención en K=48 ≥ 95 % |

## 4. Fases

### Fase 0: local, 0 € (ahora)

1. Práctica nueva `b3_5_qwen4_ladder/` (AGENTS.md §6: `run.sh --smoke-test`, README, `artifacts/`). Contiene `datasets_manifest.json`, `gates.json`, `scripts/build_8domain_splits.py` y `artifacts/ablation_ladder.json`.
2. Parametrizar, sin duplicar, `extract_ple_v2.py` (`--base`, `--tau`), `e1_select_v2.py` (`--k`) y `stream_surgery_bf16.py` (`--k`).
3. **Barrido PLE (cambio 1).** Base por cabeza `B_c` ∈ {74k (b3_4), 250k, 500k, 1M, 1,5M} × τ ∈ {1, 2, 3}.

   | Base por cabeza | Filas totales | BF16 |
   |---|---|---|
   | 74k | 1,19M | 0,30 GB |
   | 250k | 4M | 1,02 GB |
   | 500k | 8M | 2,05 GB |
   | 1M | 16M | 4,1 GB |
   | 1,5M | 24M | 6,14 GB |

   - Test unitario: `head_layout(b)` → filas ≈ 16·b.
   - Se miden Exact Hit, Zero Miss y Poisoning, y después el KL de 1a.
4. **Peldaños 0 y 1a, carril analítico:** G0, caché de logits top-64 del 35B y GPQA-MC del 35B con `layer_stream`.
5. **Selección (cambio 9).** Criterio nuevo `C5` en `e1_select_v2.py`:
   - (a) REAP **normalizado por capa y por dominio**: cada vector de dominio en la capa *l* suma 1 (ppm), luego se promedian los 8 dominios.
   - (b) `+ α · backbone` normalizado, α ∈ {0,15; 0,25}.
   - (c) **Protección incondicional de los top-8 del `clean_syntax_backbone` por capa**, por número de activaciones.
   - (d) Sin ratios contrastivos.
   - `router_cal` con `<think>` según la §1. Hay que ampliar `--selftest`.
   - Antes, `stream_stats_v2.py` sobre el `router_cal` nuevo, con estadísticas por dominio.
6. **1b:** máscara −∞ con K ∈ {128, 144} → G-K. También K ∈ {96, 80} para preparar la 3A. Materializar el 20B ganador en BF16.
7. Carril analítico completo de 1b y conversión GGUF Q4_K_M (`conversion/qwen4exp.py`, paridad S2 de las claves `ple.*`) para la columna de delta Q4.
8. Tests de los huecos de cobertura: cirugía con K variable, `C5`, `head_layout` y splits disjuntos.

### Fase 1: infraestructura de Modal (AI-infra-study `infra/modal-train/`)

- `modal_app.py`: Volume `qwen4-ladder`, imagen fijada por digest y funciones `cpu_surgery`, `heal`, `lora`, `lora35_h200`, `merge_prune`, `gen_eval` y `synth_qa`. Checkpoints en el Volume cada N pasos.
- `preflight_modal.py`: reutiliza `preflight_paid_run.py` (py_compile, tests, Gate 0 en CUDA con `tiny_model.py`, hash del bundle y tope en $) y añade la **prueba de reanudación tras matar el proceso**.
- Spend limit de 0 $ por encima de los créditos, `timeout`, `max_containers=1` y un registro local de gasto.
- AGENTS.md §5.9 se extiende a Modal y `LECCIONES_GPU_DE_PAGO.md` gana una sección de Modal.

### Fase 2: entrenamiento y evaluación por meses

**Mes 1 (≤ 30 $):**

| Orden | Paso | GPU | Tope |
|---|---|---|---|
| 1 | **M0:** humo de Volume, checkpoint, preemption y reanudado | L4 | 0,5 $ |
| 2 | **S0-probe (cambios 2 y 11):** sondas zero/noise (`make_probe_lora.py` adaptado a Qwen4) sobre el 20B de 1b (si no está listo, el 9B v3), por clase de módulo, en vLLM y SGLang. Además: carga de metadatos de la PLE compacta y VRAM real en FP8 (¿la PLE queda en BF16 o FP8? ¿cuánto KV libre?) → G-S0-probe | L40S | 2 $ |
| 3 | Sesión H200 única: **carril generativo del 0** + **generación `synth_qa`** (Q&A/CoT del 35B a partir de documentos planos, para `lora_train_d` y la parte destilada de `healing_train`) | H200 | 8 $ |
| 4 | Carril generativo de 1b → **G-1c disparo** | L40S | 2 $ |
| 5 | **1c** (si se dispara): CE con `heal_lib` sobre `healing_train` con 30–40 % de instrucciones y CoT → **G-1c aceptación** + carril generativo de 1c | H100 + L40S | 11 $ |
| 6 | Si sobra: LoRAs piloto del Paso 2 (CODIFICACION y CIENCIA) | H100 | 2 $ |

**Mes 2 (≤ 30 $):**
- **Paso 2:** 8 LoRAs sobre el tronco que haya ganado el gate 1c (7,5 $).
  - `r=16/32`, `α=2r`, loss enmascarada en el prompt, `router_aux_loss=0`.
  - Módulos según G-S0-probe: atención + `*_exps` (+ `mlp.gate` solo si el gate lo admite).
  - Exportación doble: estado de `heal_lib` → safetensors al estilo PEFT (vLLM/SGLang/fusión) → GGUF con `convert_lora_to_gguf.py`.
  - Paridad de logits LoRA frente al fusionado.
- Carril generativo de 2 → **G-2** (3 $).
- **0+ (cambio 3):** 35B + LoRA_d en **H200, BF16 nativo**, con la PLE exacta congelada en la RAM del host (≥ 64 GB) y el mismo `heal_lib` y la misma receta que el Paso 2 (unos 10 $). Pilotos primero y después los 6 restantes.
- Carril analítico de 2 y 0+ a 0 €.
- ~~**B2.2 completo (cambio 11)**, 3 $~~ **No se ejecuta** (G-S0-sglang → `all_domains_vllm`, 2026-12-16). Los 3 $ se reasignan:
  - **2 $ → 0+** (35B + LoRA_d en H200), que estaba ajustado a unos 10 $ para 8 dominios: tope de 12 $.
  - **1 $ → reserva de relanzamientos** del mes (S0 necesitó 5 intentos antes de medir; ver `LECCIONES_GPU_DE_PAGO.md`).
  - El TTFT de vLLM con multi-LoRA intercalado y los dos regímenes de prefijo (< 1088 y > 1088) se mide igual dentro del carril
    generativo de 2 (mismo motor, sin coste extra): sirve para dimensionar el servido aunque ya no haya comparación entre motores.

**Mes 3 (≤ 30 $):**
- Carril generativo de 0+ (H200, 5 $).
- Despliegue de servido y demo (Fase 3), 8 $/mes desde ahora.
- 3A: curado del 14B con la misma mezcla de `healing_train` (7 $).

**Mes 4 (≤ 30 $):**
- 3A: 8 LoRAs y carril generativo → G-3A (7 $).
- **3B pilotos (cambio 7)**, en CODIFICACION y CIENCIA:

  | Paso | Coste |
  |---|---|
  | (i) Si el Paso 2 no entrenó `mlp.gate`: pasada corta de concentración con `mlp.gate` descongelado y `router_aux_loss=0` | unos 1 $ por dominio |
  | (ii) Fusionar LoRA_d → 20B_merged_d | CPU, 0 € |
  | (iii) Recalibrar el router con `router_cal_d` + 15 % de backbone | CPU, 0 € |
  | (iv) **Poda 128 → 48 con la PLE del 20B fija**, y medida | — |
  | (v) **Por separado:** recompactar la PLE al dominio, y medida aislada | CPU, 0 € |
  | (vi) Micro-curado KL frente a 20B_merged_d con la mejor combinación | unos 3 $ por dominio |

- **Control b3_4 + LoRA_d** en los dos pilotos (unos 2 $). Carril generativo de 3B y del control (3 $).
- → **G-3B Go/No-Go**.

**Mes 5 en adelante:**
- Con Go: los 6 dominios restantes en K=48 (un mes de crédito o más), y K=32 solo si se cumple su condición, empezando otra vez por los pilotos.
- Con No-Go: la 3B se cierra y se documenta, y el crédito va a la demo.

### Fase 3: servido (topology-moe-gateway; entra en el Mes 3)

> **Superada (2026-12-19).** B3.5 se cerró en `NO GO`; esta fase se ejecutó finalmente con el micro-LLM denso de [B3.6](../b3_6_micro_llm_distill/README.md) (`Qwen3.5-4B` FP8 + Multi-LoRA en `1× L4`, no el 20B en `L40S` descrito abajo). El diseño de abajo se conserva como registro de la decisión original; lo que sirve hoy es lo de `PRODUCTION_CONTRACT.md` y `docs/SERVING_MATRIX.md` (gateway).

1. **`serving/modal_vllm.py`:** imagen `vllm/vllm-openai:qwen4` fijada, `--enable-lora --lora-modules … --max-loras 4 --max-lora-rank 32 --enable-prefix-caching --prefix-match-unit … --quantization fp8`.
   ~~**`serving/modal_sglang.py`**~~: descartado por G-S0-sglang (2026-12-16).
   Las dos: L40S, `scaledown_window=90`, `max_containers=1`, Volume de pesos y middleware `X-Gateway-Secret`.
2. **Gateway:**
   - `Engine` gana `"self_hosted"`. Nuevo `src/engines/self-hosted.ts`, que reutiliza `runExternal` de `transport.ts`.
   - Registro: `{engine:"self_hosted", backend:"vllm"|"sglang", model:"<adapter>"}`. En SGLang, `base:adapter`.
   - Turnos híbridos: el LoRA de `top1`.
   - `SELF_HOSTED_ROLLOUT="override_only"` en `src/engine-policy.ts`; si falla, cadena de `failover.ts`.
   - Secretos: `MODAL_VLLM_URL`, `MODAL_SGLANG_URL` y `MODAL_GATEWAY_SECRET`.
3. **Arranque en frío:**
   - SSE con `status` (`routing`, `waking_gpu`) y `: heartbeat` cada 5 s (`src/sse.ts`, `src/streaming/openai-stream.ts`).
   - El Worker espera a `/health` antes de mandar la petición, así que nunca choca con el límite de 150 s de Modal.
   - `POST /v1/warm`.
4. **Web:** selector de peldaño y página de ablación que lee `ablation_ladder.json`.
   Si se agotan los 8 $ del mes, el flag pasa a `off` y responde el failover.

### Fase 4: publicación (CV, a medida que se cierran los gates)

- **Hugging Face:** `Theunixroot/Qwen4-20B-A3B` en BF16, con la versión FP8 lista para servir, GGUF Q4_K_M y los LoRAs. Después, los especialistas 3B que pasen el gate.
  - Model cards con la escalera, las columnas de los dos carriles y la de Q4, el coste por peldaño y las licencias de los datos (cadena limpia, cambio 10).
- **Artículo en el campus:** `.typ` + `[[page]]` + `nav`, incluidos los resultados negativos.
- **B2.2 `[CLD]` cerrado** y demo en `moe.theunixroot.dev`.
- PRs upstream si la paridad de LoRA en MoE o el soporte de Qwen4 encuentran huecos.
- **Limpieza:** resolver la contradicción del README de b3_4 y añadir filas en `README.md` e `INFORME_RESULTADOS.md`.

## 5. Presupuesto (crédito de Modal, sin gasto fuera de él)

| Mes | Contenido | Estimado |
|---|---|---|
| 1 | M0, S0-probe, H200 (0 gen + `synth_qa`), 1b gen, 1c y pilotos | 24–26 $ |
| 2 | Paso 2, gen de 2 (con TTFT multi-LoRA de vLLM), 0+ (8 dominios, tope 12 $) y 1 $ de reserva; B2.2 no se ejecuta | 24–27 $ |
| 3 | Gen de 0+, demo y curado de 3A | 20 $ |
| 4 | LoRAs y gen de 3A, pilotos 3B, control y gen | 22 $ + demo 8 $ |
| 5+ | 3B con Go (unos 22 $/mes) o solo demo | ≤ 30 $/mes |

Lo que no quepa en un mes **pasa al siguiente**. No se paga nada fuera del crédito.

## 6. Ficheros críticos

- **AI-infra-study:**
  - Nuevos: `b3_5_qwen4_ladder/`, `infra/modal-train/` y tests nuevos.
  - Cambios: `b3_4_qwen4_9b_surgery/scripts/{extract_ple_v2,e1_select_v2,stream_surgery_bf16,stream_stats_v2}.py` (parámetros y `C5`).
  - Reutilizados: `train/heal_lib.py` y `b2_2_vllm_vs_sglang/{run_compare.sh,run_load_suite.py,bench_client.py}` (regímenes de prefijo y multi-LoRA intercalado).
  - Retoques: `AGENTS.md` §5.9, `LECCIONES_GPU_DE_PAGO.md`, `README.md`, `INFORME_RESULTADOS.md`.
- **topology-moe-gateway:** `serving/`, `scripts/probe-lora/`, `src/engines/*`, `src/engine-policy.ts`, `src/env.ts`, `src/sse.ts`, `src/routes/*`, `wrangler.toml`, `web/src/platform/*`, `test/*`.
- **llama.cpp:** solo si la paridad lo exige.

## 7. Verificación

- **Fase 0:**
  - `python3 -m unittest discover -s tests -v` y `(cd b3_5_qwen4_ladder && ./run.sh --smoke-test)`.
  - El commit de `gates.json` es anterior al primer artefacto de medición (`git log`).
  - El manifiesto no tiene CC-BY-SA ni NC en conjuntos de entrenamiento (test automático).
  - El test de unidades de la PLE pasa y G0 pasa.
- **Fase 1–2:**
  - `preflight_modal.py` en verde antes de cada `modal run`, con el reanudado demostrado en M0.
  - Gasto comprobado en el panel tras cada paso.
  - Paridad de logits entre LoRA y fusionado (motor y GGUF).
  - Cada gate escribe su veredicto en `artifacts/` con IC95.
- **Fase 3:**
  - `npm test` y `npm run e2e`.
  - Humo con Modal dormido: `waking_gpu` en menos de 200 ms, heartbeats cada 5 s y luego los tokens.
  - CODIFICACION va a SGLang (si G-B2.2 lo mantiene) y NUTRICION a vLLM, con su adaptador.
  - 429 al superar `DEMO_IP_DAILY`; failover con Modal caído.
- **Fase 4:** `python tools/build_site.py --strict`; cada cifra enlaza a `artifacts/`.

## 8. Supuestos sin verificar (cada uno con su gate)

- Que Starter permita *workspace budget* (antes de M0).
- Que vLLM y SGLang apliquen LoRA a expertos y router en Qwen4, y que carguen la PLE compacta y un `num_experts` podado (S0-probe).
- Que SGLang con radix cache funcione en Qwen4 (S0-probe / B2.2).
- La reutilización de BOE y EUR-Lex, y la composición de licencias de `data_heal` v3 (manifiesto).
- El rendimiento en tok/s del healing y de los LoRA en 20B/35B (M0; los topes se recalibran con lo medido).

## 9. Antes → Después (los 11 cambios)

| # | Antes | Después | Dónde |
|---|---|---|---|
| 1 | `B_c` ∈ {250k, 500k, 1,19M, 2,5M} con unidades ambiguas | Base por cabeza {74k, 250k, 500k, 1M, 1,5M} = 1,19M–24M filas (0,30–6,14 GB), comprobada con `head_layout` y su test | §4 F0.3, G-PLE |
| 2 | S0 en el Mes 2, después de entrenar los LoRA | S0-probe en el Mes 1, tras M0 y antes del Paso 2; `mlp.gate` solo si se sirve, si no en la pasada de concentración previa a la 3B; B2.2 completo en el Mes 2 | §4 Mes 1.2, Mes 2, Mes 4.i |
| 3 | 0+ con NF4 propio en H100 | 0+ en H200, BF16 nativo, PLE exacta en RAM del host y el mismo `heal_lib` | §4 Mes 2 |
| 4 | Healing con CE sobre prosa | `healing_train` con 30–40 % de instrucciones y CoT `<think>` y destilado del 35B; 1c no puede empeorar el QA | §1, G-1c aceptación |
| 5 | Gate de ±2–3 puntos en GPQA | Disparo por KL + macro-QA pareado (McNemar / bootstrap IC95); GPQA solo como diagnóstico | §2, G-1c |
| 6 | Precisiones y protocolos mezclados entre peldaños | Carril analítico BF16 y carril generativo FP8 vLLM idénticos en todos los peldaños (incluidos 0 y 1b), más una columna de delta Q4 | §2 |
| 7 | 3B en 8 dominios × 2 K sin control | Control b3_4 + LoRA_d, poda y PLE desacopladas, y Go/No-Go tras 2 pilotos en K=48 | §4 Mes 4, G-3B |
| 8 | Documentos planos en SFT, 50/50 forzado y ESCRITURA sin eval | `lora_train_d` solo con pares, ≤ 3 épocas en ES (o 35/65) y protocolo de ESCRITURA (juez ciego pareado + distinct-n y repetición) | §1, §2 |
| 9 | REAP-total sin normalizar | `C5`: REAP normalizado por capa y dominio, `<think>` en `router_cal` y protección dura de los top-8 del backbone | §4 F0.5 |
| 10 | Wikipedia y ALIA (CC-BY-SA) en entrenamiento | Fuera de los pesos; solo licencias permisivas; auditoría de `data_heal`; BOE/EUR-Lex sujetos a verificación | §1 |
| 11 | S0 sin PLE ni VRAM; B2.2 sin estratificar | S0-probe comprueba la carga de la PLE compacta y la VRAM en FP8; B2.2 mide < 1088 y > 1088 tokens con multi-LoRA intercalado antes de aplicar la regla del 15 % | §4 Mes 1.2, Mes 2, G-B2.2 |
