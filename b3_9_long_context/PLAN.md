# B3.9 · Plan: ventana de contexto larga para `Qwen3.5-4B` + Multi-LoRA (TD-1), precios por tramos (sin definir) y diseño de caché

> **Estado (2026-12-19): plan propuesto, sin ejecutar y sin commit.** Ninguna cifra de este documento es un resultado de B3.9.
> Las cifras **medidas** salen de ficheros del repo (citados) y las de **catálogo** de fuentes web (citadas, con fecha). Lo que es
> estimación propia va marcado como **supuesto** y se sustituye por la medición en cuanto exista. Los umbrales están preregistrados
> en [`gates.json`](gates.json) (formato y evaluador de [`b3_5_qwen4_ladder/ladder/gates.py`](../b3_5_qwen4_ladder/ladder/gates.py)) y se
> congelan con el commit que apruebe el operador, **antes** de la primera medición (AGENTS.md §5.1).
> **Revisión del operador (2026-12-19):** (1) las fases se aprueban tal cual; (2) los **tramos de precio quedan SIN DEFINIR** (la propuesta anterior se descarta, ver §6); (3) los SLO pasan a ser **por perfil** (§2.1);
> (4) el TPOT de cada perfil y la economía de la caché de prefijo se **investigan** (§12); (5) los **gates los verifica el agente de handover** antes de congelarlos (§12), no se dan por buenos.
> Disciplina de gasto: AGENTS.md §5.10 e [`infra/modal-train/README.md`](../infra/modal-train/README.md): un paso de pago cada vez, preflight
> gratuito antes, OK explícito del operador en cada lanzamiento, parar tras un fallo y anotar en el ledger.

## Contexto

Origen: TD-1 de `docs/SERVING_MATRIX.md` (gateway). Criterio decidido por el operador: **el tope de un prompt es el tope de la ventana
del modelo servido**, y de él se deriva el resto (qué va a Modal, qué se desborda a Workers AI, cómo se factura). Hoy ese tope es una
opción de despliegue, no un límite del modelo.

| Dato | Valor | Fuente |
|---|---|---|
| Ventana desplegada | `--max-model-len 8192` (literal en `build_vllm_cmd`) | gateway `serving/modal_vllm.py` |
| Tope del gateway | `SELF_HOSTED_CONTEXT_WINDOW = 8_192`, `SELF_HOSTED_SAFE_PROMPT_LIMIT = 6_656` (reserva de salida 1.536), `SELF_HOSTED_TTFB_MS = 65_000` | gateway `src/engines/self-hosted.ts` |
| Ventana nativa | 262.144 tokens; YaRN estático factor 4 hasta 1.010.000 (`--hf-overrides` con `rope_parameters`, `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`); puede degradar textos cortos; recomienda ≥ 128k de contexto para conservar el *thinking* | [model card](https://huggingface.co/Qwen/Qwen3.5-4B) (consultada 2026-12-19) |
| Arquitectura | 32 capas = 8 × (3 Gated DeltaNet + 1 Gated Attention); atención: 16 cabezas Q, 4 KV, `head_dim` 256, RoPE parcial (64 de 256); hidden 2.560 | model card; `b3_6/artifacts/s0_b_probe.json` |
| VRAM en la L4 | pesos FP8 4,71 GiB; L4 23.034 MiB totales | `b3_6/artifacts/s0_b_probe.json` |
| KV libre (prod, `--max-loras 4`, `gpu-memory-utilization 0.90`) | **12,69 GiB = 218.453 tokens** | `b3_6_micro_llm_distill/README.md` §1 |
| Arranque sin snapshot / con snapshot | 280,35 s (`engine_load_s`) / 20,54 s media cliente; construcción del snapshot en producción 366 s | `b3_6/artifacts/snapshot_probe_b1.json`, `ledger_b.jsonl` (`closure_b2_prod_deploy_and_smoke`) |
| vLLM de la imagen | build de desarrollo `0.1.dev26393+gf247de72b` (digest `sha256:5db7…88ae`) | `b3_6/artifacts/*_meta.json`, `serving/modal_vllm.py` |
| Entrenamiento de los LoRA | secuencias ≤ 1.536–1.792 tokens; evaluados con prompts cortos (84 a ~2k) | `modal_b_distill.py` (`max_seq_len`), `gen_b1_domain_v2.jsonl` |
| TTFT / ITL / goodput | **no medidos** (TD-3) | `PRODUCTION_CONTRACT.md` §2 |

**KV por token, dos lecturas (importante para dimensionar).** La KV teórica de las 8 capas de atención es
8 × 2 (K, V) × 4 cabezas × 256 × 2 B = **32 KiB/token en bf16**. La capacidad efectiva que reporta vLLM es
12,69 GiB / 218.453 = **~62,4 kB/token** (1,9× la teórica), y en `s0_b_probe.json` varía entre 62 y 67 kB/token según la
configuración. **Supuesto:** la diferencia es la sobrecarga del gestor híbrido de vLLM (estado de Gated DeltaNet por bloque con caché de
prefijo y alineación de páginas). Este plan dimensiona con la cifra **efectiva** (conservadora) y la Fase 2 mide `kv_tokens` directamente
en cada ventana, que es lo único que decide.

| Ventana | KV efectiva bf16 (62,4 kB/token) | KV fp8 pesimista (solo se reduce la parte de atención: 46,0 kB/token) | KV teórica fp8 (16 KiB/token) | ¿Cabe en la L4 (12,69 GiB)? |
|---|---:|---:|---:|---|
| 32.768 | 1,9 GiB | 1,4 GiB | 0,5 GiB | sí |
| 65.536 | 3,8 GiB | 2,8 GiB | 1,0 GiB | sí |
| 131.072 | 7,6 GiB | 5,6 GiB | 2,0 GiB | sí |
| 262.144 | 15,2 GiB | **11,2 GiB** | 4,0 GiB | solo con fp8 |
| 1.010.000 | 58,7 GiB | 43,3 GiB | 15,4 GiB | no; H100: ~64 GiB libres (**supuesto**: 0,90 × 79,6 GiB − 7,6 GiB no-KV medidos en la L4) |

Conclusión previa: 1M cabe en una H100 incluso con la lectura efectiva bf16 (58,7 de ~64 GiB, sin margen), y con KV fp8 con holgura
(43 GiB pesimista). La H200 (141 GB) solo hace falta si la Fase 5a mide menos KV del previsto.

## 1. Tarifas usadas (catálogo de Modal, consultado el 2026-12-19)

Fuente: [modal.com/pricing](https://modal.com/pricing), consultada el 2026-12-19; coinciden con `infra/modal-train/modal_budget.py` (2026-12-16).

| Recurso | Por segundo | Por hora |
|---|---:|---:|
| L4 | $0,000206 | $0,7416 |
| H100 SXM5 | $0,001192 | $4,2912 |
| H200 SXM | $0,001386 | $4,9896 |
| CPU (núcleo físico) | $0,0000131 | $0,0472 |
| Memoria (GiB) | $0,00000222 | $0,0080 |

`modal_budget.py` y los ledgers solo cuentan la GPU. Este plan añade **CPU y RAM** (supuesto de reserva: L4 con 2 núcleos + 16 GiB =
$0,222/h; H100/H200 con 4 núcleos + 32 GiB = $0,444/h). Tarifa efectiva: **L4 $0,964/h, H100 $4,735/h, H200 $5,434/h.**

Costes unitarios recurrentes (tarifa efectiva de la L4): arranque en frío sin snapshot de 280 s = **$0,075** (solo GPU: $0,058, la cifra de
B3.6); reconstrucción del snapshot de 366 s = **$0,098**. **Cada cambio de `--max-model-len` o de `--kv-cache-dtype` paga los dos: ~$0,17.**

## 2. Modelo de coste de prefill y decodificación (supuesto hasta la Fase 2)

Sin TTFT medido (TD-3), las estimaciones de este plan usan un modelo de FLOPs explícito, que la Fase 2 sustituye por lo medido:

- FLOPs de prefill de un prompt de *n* tokens ≈ 2·P·n + 16·n²·D, con P = 4·10⁹ (contado a mitad por ir en FP8), D = 16 × 256 = 4.096 y 8 capas de
  atención causal. Las capas Gated DeltaNet son lineales en *n* y van dentro de P.
- Rendimiento efectivo: L4 40 TFLOP/s (33 % de los 121 TFLOPS bf16 densos, [NVIDIA L4](https://www.nvidia.com/en-us/data-center/l4/) y
  [Lenovo Press](https://lenovopress.lenovo.com/lp1717-nvidia-l4-24gb-pcie-gen4-passive-gpu)); H100 200–400 TFLOP/s (20–40 % de 989 TFLOPS bf16
  densos, [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/)).
- Decodificación a contexto largo: limitada por ancho de banda (L4 300 GB/s; H100 3,35 TB/s): cada paso lee la KV de la secuencia y los pesos.

| L | Prefill L4 (supuesto) | Tok/s de prefill | ¿Cabe en `SELF_HOSTED_TTFB_MS` = 65 s? |
|---|---:|---:|---|
| 8k | 0,9 s | ~8.800 | sí |
| 32k | 5,0 s | ~6.500 | sí |
| 64k | 13,6 s | ~4.800 | sí |
| 128k | 41 s | ~3.200 | justo |
| 262k | 139 s | ~1.900 | **no** (además roza el límite de 150 s por petición de Modal que cita `self-hosted.ts`) |
| 1M (H100) | 174–348 s | 2.900–5.700 | no aplica: servicio aparte |

Lectura: incluso si 262k cabe en memoria, **la ventana útil de producción en la L4 la limita el TTFT**, no la VRAM. Por eso G3-128K exige
TTFT p95 ≤ 60 s y G3-262K es solo un encaje técnico.

### 2.1 SLO objetivo por perfil (decisión del operador, 2026-12-19)

| Perfil | TTFT objetivo | TPOT objetivo | Estado |
|---|---|---|---|
| **Chat** | **TTFT p95 ≤ 1 s a 80.000 tokens con la caché de prefijo poblada** (turnos 2+ o prefijo ya visto; R4) | **p50 ≤ 40 ms, p95 ≤ 100 ms** (R1) | fijado 2026-12-20; gates G2-LAT y G3-128K |
| **Agente** | **45 a 120 s con fallo de caché** (primer turno); con acierto, el de chat | p50 ≤ 50 ms, p95 ≤ 150 ms (R2; el de chat es más estricto y es el que se mide) | fijado 2026-12-20; TTFT de fallo en G2-LAT/G3-* |

**Los SLO se miden en caliente (decisión del operador):** contenedor ya activo, sin arranque en frío. El arranque en frío (restauración de snapshot, `20,54 s` medidos en B3.6 con ventana de 8k) se mide y se informa **aparte**, no cuenta contra el SLO de TTFT. Queda por fijar en R4 si "en caliente" incluye además la **caché de prefijo ya poblada** (prefijo de 80k ya procesado): sin ella, el TTFT de 1 s a 80k es inalcanzable según el modelo de §2.

Consecuencias para este plan (todo **supuesto** hasta medir):
- **80k tokens obligan a una ventana ≥ 131.072**: el escalón de 32k de la Fase 2 ya no es el objetivo del perfil de chat, solo un primer paso de sonda.
- **Viabilidad del TTFT de 1 s a 80k:** con el modelo de §2 el prefill de 80k en la L4 son **~19 s** (interpolado entre 64k = 13,6 s y 128k = 41 s) y en una
  H100 **~2 a 4 s** (5 a 10 veces más rápida). Un TTFT de 1 s equivale a ~80.000 tok/s de prefill y **no se alcanza en frío con ninguna de las dos GPU** según este
  modelo. Solo sería posible con **caché de prefijo** (el prefijo de 80k ya calculado, de modo que solo se procesan los tokens nuevos), con paralelismo
  entre GPU o con prefill troceado más especulación. **Es el resultado más importante que debe confirmar o refutar el agente de handover (R4 de §12)**; si
  se refuta, el SLO de chat a 80k debe reformularse (p. ej. TTFT 1 s solo con caché caliente y un valor mayor en frío).
- **Perfil de agente (45 a 120 s):** el prefill en frío a 128k en la L4 (~41 s, supuesto) cabe; a 262k (~139 s) queda fuera de rango incluso para el agente.
- Los umbrales de latencia de `gates.json` (G2-LAT, G3-64K, G3-128K, G3-262K, 20/40/60/180 s) son **provisionales** y se sustituyen por estos SLO cuando R1 a R4 concluyan.

## 3. `gates.json` (resumen; preregistrado)

| Gate | Fase | Regla (umbral) | Si falla |
|---|---|---|---|
| **G1-PARITY** | 1 | 0 discrepancias de ventana y de límite seguro entre Python y TS; 0 tests fallidos | Parar |
| **G1-EST** | 1 (CPU) | p95 de tokens reales / `estimatePromptTokens` ≤ 1,15 | Límite seguro con margen proporcional |
| **G2-BOOT** | 2 | Arranque a 32k ≤ 480 s; snapshot OK y restauración ≤ 30 s; `kv_tokens` ≥ 185.685 (−15 % de 218.453) | Mantener 8k |
| **G2-PARITY** | 2 | Top-1 igual ≥ 98 % y \|Δlogprob\| ≤ 0,05 entre 8k y 32k; los LoRA siguen cambiando la salida | Parar |
| **G2-LAT** | 2 | A 32k: TTFT p95 ≤ 20 s (base y LoRA), ITL p50 ≤ 100 ms (base) / 120 ms (LoRA) | Mantener 8k |
| **G2-PREFIX** | 2 | 2.ª petición con el mismo prefijo de 32k ≤ 25 % del TTFT de la 1.ª | La Fase 4 se replanifica (~10× más cara) |
| **G3-64K** | 3a | Arranque ≤ 480 s, restauración ≤ 30 s, `kv_tokens` ≥ 65.536, TTFT p95 ≤ 40 s | Ventana máx. 32k |
| **G3-128K** | 3b | `kv_tokens` ≥ 131.072, TTFT p95 ≤ 60 s | Ventana máx. 64k |
| **G3-FP8** | 3c | fp8 + LoRA + caché de prefijo arrancan juntos; top-1 ≥ 97 %; \|Δlogprob\| ≤ 0,10; IC95 de Δexactitud(fp8 − bf16) ≥ −1,5 pp en 400 ítems | Solo bf16; **se cierra la Fase 5** |
| **G3-262K** | 3d | Con fp8: `kv_tokens` ≥ 262.144, TTFT p95 ≤ 180 s (encaje técnico) | Ventana máx. 128k |
| **G4-BASE-L** | 4 | IC95 inferior de la caída de base (L − corto) ≥ −5 pp en 711 ítems | Ventana de Modal por debajo de L |
| **G4-LORA-{FIN,CIE}-L** | 4 | Δ(LoRA − base) en L ≥ 50 % de Δ en corto **y** IC95 inferior ≥ −3 pp **y** aguja ≥ la de base − 1/6 | LoRA activo solo hasta la L anterior |
| **G5-ENTRY** | antes de 5 | G3-FP8 aprobado y `l_max.base` ≥ 131.072 | **No hay 1M** |
| **G5-FIT** | 5a | YaRN ×4 arranca, `kv_tokens` ≥ 1.010.000, prefill de 1M sin OOM en ≤ 600 s, ITL p50 ≤ 100 ms | Parar (H200 con OK nuevo) |
| **G5-QUALITY** | 5b | Aguja ≥ 5/6 a 1M y a 262k; IC95 de Δ(YaRN − sin YaRN) en corto ≥ −2 pp; IC95 de caída de base a 1M ≥ −10 pp | 1M no utilizable |

Los gates de LoRA son por adaptador y por longitud, encadenados (`requires`): `L_max(adaptador)` es la mayor L aprobada junto con todas las
menores. Estadística: bootstrap pareado de `ladder/paired_stats.py` (10.000 remuestreos, semilla 1234), como en B3.5/B3.6.

## 4. Fases

### Fase 1: una sola constante de ventana (código, 0 €)

- **Objetivo:** que la ventana desplegada y el límite seguro (ventana − reserva de salida) salgan de una única fuente compartida por `serving/` y el
  gateway, con un test que falle si discrepan.
- **Hipótesis:** el cambio es mecánico; el riesgo es que una de las dos partes vuelva a escribir un literal.
- **Diseño propuesto:** `serving/context_window.json` = `{"max_model_len": 8192, "output_reserve_tokens": 1536}`.
  - `serving/_common.py` lo lee y exporta `MAX_MODEL_LEN`, `OUTPUT_RESERVE_TOKENS` y `SAFE_PROMPT_LIMIT`; `build_vllm_cmd` usa `MAX_MODEL_LEN`
    (desaparece el literal `"8192"`); la imagen de Modal añade el JSON junto a `_common`.
  - `src/engines/self-hosted.ts` importa el JSON (`resolveJsonModule`) y deriva `SELF_HOSTED_CONTEXT_WINDOW` y `SELF_HOSTED_SAFE_PROMPT_LIMIT`.
    Si el bundle del Worker no admite importar JSON fuera de `src/`, alternativa: el test TS parsea `_common.py` con una expresión regular.
  - Test TS (vitest) `test/context-window-parity.test.ts`: lee el JSON, comprueba los dos derivados de TS, busca literales de ventana en
    `serving/*.py` y `src/**/*.ts` y falla si encuentra otro. Test Python en `serving/test_modal_vllm.py`: `--max-model-len` del comando = JSON.
  - Comprobación de la reserva: el `max_tokens` efectivo que el gateway envía a Modal (tope de plan incluido) no puede superar
    `ventana − prompt`; si hoy puede, el test lo documenta y el gateway lo recorta.
- **Medida gratuita G1-EST (CPU):** error del estimador `estimatePromptTokens` (~3,5 caracteres/token) frente al tokenizer real de Qwen3.5 en
  500 prompts. A 8k un 15 % de error son 1.000 tokens; a 128k son 19.000: el margen tiene que escalar con la ventana.
- **Gate:** G1-PARITY y G1-EST. Prueba de mutación manual: cambiar el JSON a 8.000 y comprobar que el test falla.
- **Qué cambia en producción:** nada funcional (la ventana sigue en 8.192); se cambian fuentes, no valores.
- **Ficheros:** gateway: `serving/context_window.json` (nuevo), `serving/_common.py`, `serving/modal_vllm.py`, `serving/test_modal_vllm.py`,
  `src/engines/self-hosted.ts`, `test/context-window-parity.test.ts` (nuevo), `docs/SERVING_MATRIX.md` (TD-1). Investigación:
  `b3_9_long_context/scripts/estimator_error.py` (CPU) y su artefacto.
- **Coste:** $0.

### Fase 2: sonda a 32.768 en la L4

- **Objetivo:** medir arranque (con y sin snapshot), KV libre, TTFT, ITL y rendimiento a 8k/16k/32k, en `base` y con `lora_finanzas_sft`.
- **Hipótesis:** a 32k el KV libre apenas cambia (la VRAM no-KV depende poco de la ventana) y el TTFT p95 queda muy por debajo de 20 s (supuesto §2: 5 s).
- **Cómo:** app aislada `b3-9-long-context-probe` (patrón de `b3_6/modal_b_snapshot_probe.py`: deploy explícito, `modal app stop` al terminar,
  escrituras solo en `/vol/b3_9/`); **nunca** se toca la app de producción `qwen4-vllm` ni su snapshot. Misma imagen por digest, mismos flags que
  `build_vllm_cmd` salvo `--max-model-len 32768`.
  1. Arranque sin snapshot: `engine_load_s`, `kv_tokens` y GiB de KV del log de vLLM.
  2. Paridad 8k frente a 32k: 50 prompts cortos fijos, top-1 y logprob a T=0 (la referencia a 8k se mide en la misma sesión con un arranque previo
     o se toma de `snapshot_probe_b1.json` si coincide el prompt).
  3. Latencia: prompts sintéticos deterministas de 8k/16k/32k, 5 repeticiones (se descarta la 1.ª), `stream=true`, 256 tokens de salida, en
     `base` y en `lora_finanzas_sft` → TTFT p50/p95, ITL p50/p95, tok/s de prefill y de decodificación.
  4. Rendimiento: concurrencia {1, 2, 4} con prompts de 16k → tok/s agregados y TTFT p95 (primer punto de *goodput* de TD-3).
  5. Caché de prefijo (G2-PREFIX): mismo prefijo de 32k con dos sufijos distintos.
  6. Snapshot: construcción y 3 restauraciones (tiempo cliente hasta el primer token).
- **Gates:** G2-BOOT → G2-PARITY → G2-LAT; G2-PREFIX como diagnóstico que decide la Fase 4.
- **Riesgo:** que el gestor híbrido reserve más memoria no-KV al subir la ventana (activaciones del perfilado) y el KV caiga; que el snapshot se
  comporte distinto. Ambos los detecta G2-BOOT.
- **Qué cambia en producción si pasa:** propuesta (con OK aparte) de `max_model_len` = 32.768 en `serving/context_window.json`, redeploy y
  reconstrucción del snapshot; el gateway deriva el límite seguro solo (Fase 1). Regla provisional: LoRA solo con prompts ≤ 8k hasta que G4
  diga otra cosa (por encima, `base` en Modal). Actualizar `PRODUCTION_CONTRACT.md` y TD-1 en el mismo cambio.
- **Coste (L4 a $0,964/h efectivo):**

  | Paso | s |
  |---|---:|
  | Arranque sin snapshot a 32k | 280 |
  | Paridad + latencia (3 L × 2 brazos × 5 rep. × ~11 s) + concurrencia (3 × 2 × 60 s) + prefijo | 750 |
  | Construcción del snapshot | 366 |
  | 3 restauraciones con prueba | 150 |
  | Carga desde el Volume y margen | 120 |
  | **Total esperado** | **1.666 s = 0,46 h → $0,45** (solo GPU $0,34) |

  **Peor caso:** `timeout` de 60 min = $0,96; con un relanzamiento como máximo (S0 necesitó 5 intentos en B3.5) = **$1,93**.

### Fase 3: 65.536, 131.072 y KV en FP8 hacia 262.144 (L4)

- **Objetivo:** encontrar la mayor ventana servible en la L4 y comprobar si `--kv-cache-dtype fp8` es compatible con Gated DeltaNet + LoRA + caché de
  prefijo en la build de la imagen.
- **Hipótesis:** 64k y 128k caben en bf16 (tabla de Contexto); 262k solo con fp8; el TTFT a 262k (~139 s, supuesto) no cabe en el presupuesto de 65 s.
- **Preflight gratuito específico:** leer el código de vLLM en el commit `f247de72b` (GitHub) para confirmar (a) que `kv_cache_dtype=fp8` se aplica a las
  capas de atención de `Qwen3_5ForConditionalGeneration` y no a los estados de Gated DeltaNet (estos usan el dtype de caché de Mamba), (b) que no
  hay una incompatibilidad declarada de fp8 con LoRA o con la caché de prefijo de modelos híbridos y (c) el soporte de RoPE YaRN con `mrope_interleaved`
  (para la Fase 5). No hay fuente pública que confirme fp8 KV para Qwen3.5: el blog de vLLM sobre Qwen3-Next solo confirma el gestor híbrido
  ([vllm.ai/blog/qwen3-next](https://vllm.ai/blog/qwen3-next)). Si el código lo descarta, G3-FP8 se da por fallido sin gastar.
- **Sub-pasos (uno por lanzamiento, cada uno con su OK):**

  | Paso | Contenido | s esperados | Esperado | Peor caso (`timeout`) |
  |---|---|---:|---:|---:|
  | 3a | 64k bf16: arranque 280–420 s, latencia a 64k (2 brazos × 3 rep. × ~20 s), concurrencia {1, 2, 3}, snapshot 366 s + restauración | 1.300 | $0,35 | 45 min = $0,72 |
  | 3b | 128k bf16: arranque, latencia a 128k (2 × 3 × ~47 s), concurrencia 2, snapshot + restauración | 1.250 | $0,33 | 45 min = $0,72 |
  | 3c+3d | fp8 a 128k: arranque, paridad con 3b (50 cortos + 20 de 32k), 400 ítems cortos fp8 y bf16 (dos arranques); fp8 a 262k: arranque, latencia (2 × 3 × ~145 s), snapshot | 2.320 | $0,62 | 90 min = $1,45 |
  | Reserva | 1 relanzamiento de 60 min | — | — | $0,96 |
  | **Total** | | **4.870 s = 1,35 h** | **$1,30** | **$3,86** |

- **Gates:** G3-64K → G3-128K; G3-FP8 (requiere G3-64K) → G3-262K.
- **Riesgo:** fp8 KV no soportado o con pérdida en este híbrido; caché de prefijo desactivada en silencio con fp8; arranque > 480 s a 262k por el perfilado.
- **Qué cambia en producción si pasa:** la ventana de producción pasa a la mayor L con G3 aprobado **y** TTFT p95 ≤ 60 s **y** G4-BASE aprobado
  (no antes de la Fase 4). Con 128k aprobada, el perfil de agentes de TD-4 (8k de *system prompt* + decenas de miles) cabe en Modal y se cumple la
  recomendación de la model card de ≥ 128k para el *thinking* del `xl`. 262k solo si se sube `SELF_HOSTED_TTFB_MS` y se resuelve el límite de 150 s
  de Modal con streaming; si no, el tramo 128k–262k sigue en Workers AI.
- **Ficheros:** investigación: `b3_9_long_context/modal_b9_probe.py` (Fases 2 y 3, parametrizado por ventana y dtype), `artifacts/probe_{32k,64k,128k,fp8}.json`.
  Gateway (solo si pasa y con OK): `serving/context_window.json`, `serving/modal_vllm.py` (`--kv-cache-dtype fp8` si G3-FP8), `docs/SERVING_MATRIX.md`.

### Fase 4: ¿aguantan los LoRA contextos largos?

- **Objetivo:** decidir, por adaptador, hasta qué longitud se mantiene activo; por encima se sirve `base`. Y comprobar que `base` no se hunde con relleno.
- **Hipótesis:** los LoRA (entrenados con ≤ 1.792 tokens) conservan su ventaja a 8k–32k y pueden perderla a 64k–128k; `base` es nativo hasta 262k.
- **Diseño (pareado, objetivo, sin juez):**
  - Ítems: los objetivos de `gen_b1_domain_v2.jsonl` enrutados a cada LoRA: **FINANZAS 407** (finqa 300 + mmlu_prox_es 107) y **CIENCIA 304**
    (mmlu_prox_es 176 + headqa_es 128). Extractor y formato de prompt de `modal_b_eval.py`.
  - Longitudes: corto (original), 8k, 32k, 64k, 128k (262k solo si G3-262K pasa). Brazos: `base` y el LoRA del dominio, mismos ítems.
  - Relleno `haystack.L`: prosa neutra de dominio público, determinista, idéntica para todos los ítems de una longitud y colocada **antes** del ítem
    (perfil de historial largo / agente). Así la caché de prefijo calcula el relleno una vez por brazo y longitud (requiere G2-PREFIX).
  - Aguja en pajar: cifra de 7 dígitos en profundidades {10, 50, 90} %, 2 agujas, a 32k/64k/128k, en ambos brazos (36 prefills únicos).
  - Diagnóstico sin gate: bucles de ESCRITURA (48 prompts, criterio `loops>0.2` de B3.6) a 32k.
  - Potencia: con ~300–400 ítems por dominio y ~15 % de discordancia, el error estándar de Δ pareado es ~2 pp (supuesto); por eso el umbral es
    "conserva ≥ 50 % de la ventaja corta y el IC95 inferior ≥ −3 pp" y no una no-inferioridad más estrecha que el ruido.
- **Gates:** G4-BASE-{32K,64K,128K}; G4-LORA-{FIN,CIE}-{8K,32K,64K,128K} encadenados.
- **Riesgo:** que la caché de prefijo no funcione con este híbrido (G2-PREFIX): sin ella, 711 ítems × 2 brazos × 4 longitudes son ~330 M tokens de
  prefill, unas 15–30 h de L4 ($14–29): **no cabe**; la fase se replanifica con N y longitudes menores y OK nuevo. Que el relleno neutro
  sobreestime la robustez frente a un historial real (diagnóstico opcional con relleno "difícil" de otros documentos de finqa a 32k).
- **Qué cambia en producción si pasa:** `ACTIVE_LORAS` no cambia; el gateway gana un umbral por adaptador (`lora_max_prompt_tokens`, en la misma
  fuente única de la Fase 1) por encima del cual pide `model: "base"` y reactiva las fichas (`DOMAIN_FACTS`). La ventana de Modal queda en
  `min(G3, l_max.base)`. Se actualizan `PRODUCTION_CONTRACT.md` y SERVING_MATRIX §3.
- **Coste:** arranque 300 s + relleno (2 brazos × 4 L, ~120 s) + 1.422 peticiones por longitud con sufijo corto (~40 min en total) + agujas
  (~720 s) + ESCRITURA (~300 s) + margen → **~4.150 s = 1,15 h → $1,11 esperado**; +~2.600 s (**+$0,70**) si entra 262k. **Peor caso:** `timeout`
  de 3 h = $2,89 + un relanzamiento de 60 min = **$3,86**.
- **Ficheros:** investigación: `b3_9_long_context/haystack.py` (CPU, determinista, con test), `modal_b9_quality.py`, `artifacts/quality_L*.jsonl`,
  `artifacts/g4_verdicts.json`. Gateway (con OK): fuente única + `src/engines/self-hosted.ts` / enrutado de adaptador, tests.

### Fase 5: 1.000.000 de tokens en una sola petición (H100 80 GB, YaRN, KV fp8)

- **Condición:** solo si G5-ENTRY (G3-FP8 y G4-BASE-128K aprobados). Si no, **no se llega a 1M** y la línea se cierra documentada.
- **Objetivo:** comprobar si 1M cabe, cuánto tarda el prefill y si la calidad es utilizable.
- **Decisiones de diseño:**
  - **GPU: H100 80 GB** ($4,29/h). KV necesaria a 1,01M: 43 GiB (fp8 pesimista) a 59 GiB (bf16 efectiva) frente a ~64 GiB libres (supuesto). H200
    ($4,99/h, 141 GB) solo si G5-FIT mide `kv_tokens` < 1.010.000.
  - **YaRN factor 4**, `original_max_position_embeddings` 262.144, `--max-model-len 1010000`, con las `--hf-overrides` literales de la model card.
    YaRN solo afecta a las 8 capas de atención (Gated DeltaNet no usa RoPE).
  - **KV fp8** (validado en G3-FP8). bf16 solo como diagnóstico si sobra tiempo.
  - Servicio aparte: YaRN estático degrada textos cortos según la model card; **nunca** se activa en la L4 de producción.
- **Pasos:**
  - **5a (encaje):** arranque, `kv_tokens`, un prefill de 1M, ITL a 1M con 256 tokens y un prefill de 262k con YaRN. ~900 s → **$1,18** esperado;
    peor caso `timeout` 45 min = **$3,55** (H200: $4,08).
  - **5b (calidad, OK nuevo):** aguja a 1M (3 profundidades × 2 = 6 prefills de 3–6 min) y a 262k; regresión en corto (400 ítems con y sin YaRN, dos
    arranques); QA de dominio con 1M de relleno compartido (711 ítems, solo `base`). ~3.810 s → **$5,01** esperado; peor caso `timeout` 2 h =
    **$9,47** (H200: $10,87).
- **Gates:** G5-FIT → G5-QUALITY. La aguja con 6 ensayos tiene poca potencia: un 5/6 es condición necesaria, no prueba de calidad.
- **Riesgo:** YaRN con mRoPE intercalado no soportado en la build; prefill > 600 s; OOM de activaciones en el prefill troceado; ITL a 1M de 10–20 ms
  por paso (supuesto) que hace la salida muy cara (§5).
- **Qué cambia en producción si pasa:** nada automático. Habilita una opción: un servicio Modal H100 + YaRN bajo demanda como **fallback del `xxl`
  para prompts > 248k**, que hoy devuelve `503` al degradar a `xl` (SERVING_MATRIX §2, regla 7). Coste por petición de 1M estimado en $0,21–0,41 solo
  de prefill, más el arranque en frío de una H100 sin snapshot: Nebius ($0,30/M de entrada, $1,20/M de salida) es más barato en salida, así que la
  decisión es de disponibilidad, no de coste.
- **Ficheros:** investigación: `b3_9_long_context/modal_b9_yarn.py`, `artifacts/yarn_1m_fit.json`, `artifacts/yarn_1m_quality.json`. Gateway: solo
  documentación (SERVING_MATRIX TD-1/§2) salvo decisión aparte.

## 5. Presupuesto

| Fase | Esperado | Peor caso | Cálculo del peor caso |
|---|---:|---:|---|
| 1 | $0 | $0 | CPU local |
| 2 | $0,45 | $1,93 | 2 × 60 min × $0,964/h |
| 3 | $1,30 | $3,86 | (45 + 45 + 90 + 60) min × $0,964/h |
| 4 | $1,11 (+$0,70 con 262k) | $3,86 | (180 + 60) min × $0,964/h |
| 5 (H100) | $6,19 | $13,02 | (45 + 120) min × $4,735/h |
| 5 (si hiciera falta H200) | — | $14,94 | (45 + 120) min × $5,434/h |
| **Total** | **$9,05–9,75** | **$22,67 (H100) / $24,59 (H200)** | |

**Crédito de diciembre:** comprometido $11,03 (`ledger.jsonl` $2,85 + `ledger_b.jsonl` $8,18); tope operativo $28 → quedan $16,97. Además, la app
de producción `qwen4-vllm` consume del mismo crédito desde el 18-dic: **reserva de $3 hasta fin de mes (supuesto; se lee en el panel antes de cada paso).**

| Paso | Peor caso | Acumulado (peor) | Saldo bajo el tope de $28 |
|---|---:|---:|---:|
| Inicio (ledgers + reserva de producción) | — | $14,03 | $13,97 |
| Fase 2 | $1,93 | $15,96 | $12,04 |
| Fase 3 | $3,86 | $19,82 | $8,18 |
| Fase 4 | $3,86 | $23,68 | $4,32 |
| Fase 5 (H100) | $13,02 | $36,70 | **−$8,70: no cabe** |

**Propuesta de reparto:** Fases 1–4 en **diciembre** (peor caso $9,65, deja $4,32 de margen); Fase 5 en **enero**, con el crédito nuevo:
$28 − $8 de presupuesto de servido de demo (`cost_model.json`) = $20 ≥ $13,02 (H100) o $14,94 (H200). Si las Fases 2–3 consumen relanzamientos, la
Fase 4 también pasa a enero. Nada se paga fuera del crédito.

**Registro:** propongo registrar los pasos como jobs en `infra/modal-train/jobs/b9_*.json` y anotarlos en `infra/modal-train/ledger.jsonl` (añadiendo
`b3_9_long_context` a `BUNDLE_DIRS` de `modal_budget.py`) en lugar de abrir un tercer ledger. Así `preflight_modal.py` aplica el control de
crédito existente. Pendiente de decisión (§9).

## 6. Precios por tramos de contexto: referencias y costes (**tramos SIN DEFINIR**)

> **Decisión del operador (2026-12-19): los tramos y multiplicadores propuestos en la primera versión de este plan se descartan; quedan sin definir.**
> Lo que sigue (referencias de la industria y coste por banda de longitud) es solo material de entrada para una decisión futura. Las "bandas" T0 a T4 de la tabla de costes
> describen **coste de servir**, no son bandas de precio.

**Referencias (consultadas el 2026-12-19):**

| Proveedor | Regla | Fuente |
|---|---|---|
| Anthropic, Claude Haiku 5.5 | Por encima de 100.000 tokens de prompt: entrada $0,10 → $0,50 (**5×**) y salida $0,50 → $2,50 (**5×**); la caché también sube 5×. Cuenta toda la entrada (incluidas lecturas y escrituras de caché); **la petición entera** se factura al precio alto | [platform.claude.com/docs/en/about-claude/pricing](https://platform.claude.com/docs/en/about-claude/pricing) |
| Anthropic, Claude 4.6 y posteriores (salvo Haiku 5.5) | 1M de contexto **sin recargo** ("una petición de 900k tokens se factura al mismo precio por token que una de 9k") | misma fuente |
| Google, Gemini 3.1 Pro Preview | Por encima de 200k: entrada $2 → $4 (**2×**), salida $12 → $18 (**1,5×**), caché $0,20 → $0,40 (**2×**) | [aistudio.google.com/docs/pricing](https://aistudio.google.com/docs/pricing) |
| Google Vertex AI | Si la entrada supera 200k, la tarifa larga se aplica a todos los tokens de la petición | [cloud.google.com/vertex-ai/generative-ai/pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing) |

Patrón común: el tramo lo decide la **longitud total del prompt (incluida la parte cacheada)**, se reprecia **la petición entera** y el multiplicador
de la salida es igual o menor que el de la entrada. Quien tiene modelos grandes y caché masiva tiende a quitar el recargo; quien sirve un modelo
pequeño (Haiku 5.5) lo mantiene alto, porque su coste por token es pequeño y el contexto largo lo multiplica. Es nuestro caso.

**Por qué cuesta más un tramo largo en Modal (supuestos de §2, a sustituir por lo medido en las Fases 2, 3 y 5):**

| Tramo | Dónde se sirve | Prefill (coste/M de entrada, u = 100 %) | Decodificación (coste/M de salida) | Motivo |
|---|---|---:|---:|---|
| T0 ≤ 8k | L4 | $0,023 | $0,32 (646 tok/s por lotes, TD-3) | Muchas secuencias por GPU |
| T1 8–32k | L4 | $0,032 | ~$1,8 (≈ 6,7 secuencias llenas, ~115 tok/s agregados) | Menos concurrencia |
| T2 32–128k | L4 | $0,065 | ~$6,9 (1–2 secuencias, ~30 tok/s) | KV de 7,6 GiB por secuencia |
| T3 128–262k | L4 + KV fp8 (si G3) o Workers AI | $0,109 | ~$11,4 (1 secuencia, ~18 tok/s) | GPU entera por petición; TTFT > 65 s |
| T4 > 262k | Nebius (`xxl`) hoy; H100 + YaRN si G5 | $0,31 (H100) / $0,30 (Nebius) | ~$12 (H100, fp8) / $1,20 (Nebius) | GPU de $4,29/h dedicada a un usuario |

Workers AI (Gemma-4, hasta 248k) cobra plano ($0,10 / $0,30 por M) y **no tiene caché de prefijo** (operador, 2026-12-20; la página oficial de precios no lista entrada cacheada para estos modelos). El plan es salir de Workers AI; el recargo solo refleja coste propio cuando sirve Modal.

**Tramos y multiplicadores de precio: SIN DEFINIR.** No hay propuesta vigente, ni tabla de márgenes por tramo. Antes de definir nada hacen falta: las medidas de las Fases 2 a 5, datos de uso reales (TD-5) y la decisión sobre el peso del token cacheado (R3 de §12).
**No se modifica `src/usage.ts` ni `src/plans.ts`**: la implementación espera a las medidas de las Fases 2–3 y a datos de uso.

## 7. Caché (la otra mitad de TD-4): solo diseño

- **Qué se cachea:** el *system prompt* de agente (~8.000 tokens) y las definiciones de herramientas, idénticos entre turnos y sesiones; después,
  el historial creciente de cada sesión (prefijo por conversación). En un bucle de agente el 90–96 % de la entrada es prefijo repetido (TD-4).
- **Dónde puede vivir:**

  | Opción | Ventajas | Límites |
  |---|---|---|
  | Caché de prefijo de vLLM (Modal) | Ya activada (`--enable-prefix-caching`); ahorra prefill real; por LoRA | Vive en la KV de la GPU: compite con la ventana larga; se pierde al escalar a cero (`scaledown_window=90`) y el snapshot no la conserva entre peticiones de distintos contenedores; con un modelo híbrido su eficacia no está medida (G2-PREFIX) |
  | ~~Caché del proveedor (Workers AI)~~ | **No existe** (operador, 2026-12-20) y el plan es salir de Workers AI | — |
  | Caché propia en el Worker | Independiente del motor; puede servir respuestas idénticas | No ahorra prefill (el modelo necesita la KV); solo sirve para respuestas exactas o para enrutar a la réplica caliente |

- **Interacción con la ventana larga:** cada token cacheado ocupa KV igual que uno fresco. Con 128k en la L4 caben ~1,7 contextos llenos; un *system prompt*
  común de 8k compartido por todas las sesiones cuesta 8k una sola vez (bloques compartidos), pero los historiales por sesión no se comparten. La
  ventana larga y la caché compiten por los mismos 12,69 GiB: subir la ventana reduce cuántas sesiones calientes caben.
- **Interacción con los tramos de precio:** sin definir (los tramos están sin definir, §6).
- **Qué medir primero:** (1) G2-PREFIX (¿funciona la caché de prefijo de vLLM con Gated DeltaNet?); (2) tasa real de aciertos con un bucle de agente sintético
  de 8k + historial (diagnóstico a añadir a la Fase 2 o 3, sin coste extra relevante); (3) en producción, `cached_tokens` que devuelven Modal y Workers AI
  frente a lo que factura `calculateBilledCredits`.
- **Fuera de este plan (fase posterior):** elegir dónde vive la caché, afinidad de sesión a réplica, KV offload a CPU, el peso de facturación del
  token cacheado y cualquier cambio en `src/usage.ts`.

## 8. Ficheros críticos

- **ai-infra-study** (`b3_9_long_context/`, nuevo): `PLAN.md`, `gates.json` (este commit); después `README.md`, `run.sh --smoke-test`,
  `scripts/estimator_error.py`, `haystack.py`, `modal_b9_probe.py` (Fases 2–3), `modal_b9_quality.py` (Fase 4), `modal_b9_yarn.py` (Fase 5),
  `artifacts/`. Retoques: `infra/modal-train/jobs/b9_*.json`, `modal_budget.py` (`BUNDLE_DIRS`, sobrecoste CPU/RAM), `tests/test_b3_9_*.py`
  (validación de `gates.json` con `ladder/gates.py` y del generador de relleno), `PRODUCTION_CONTRACT.md` cuando cambie la ventana,
  `README.md` e `INFORME_RESULTADOS.md` al cerrar.
- **topology-moe-gateway:** Fase 1: `serving/context_window.json`, `serving/_common.py`, `serving/modal_vllm.py`, `serving/test_modal_vllm.py`,
  `src/engines/self-hosted.ts`, `test/context-window-parity.test.ts`, `docs/SERVING_MATRIX.md`. Fases 2–4 (solo si pasan y con OK):
  `serving/context_window.json`, `serving/modal_vllm.py`, enrutado de adaptador por longitud, `docs/SERVING_MATRIX.md`. Tramos de precio: ningún fichero
  hasta que haya datos (TD-5).

## 9. Decisiones que necesita el operador

1. Los gates los verifica el agente de handover (§12 R0) y, con su informe, el operador aprueba y se congelan con un commit **antes** de medir. Los umbrales de latencia son provisionales hasta fijar los SLO por perfil (§2.1).
2. OK para la Fase 1 (código) y, después, OK independiente para cada lanzamiento de pago (2, 3a, 3b, 3c+3d, 4, 5a, 5b).
3. Reparto: Fases 1–4 en diciembre y Fase 5 en enero.
4. Ledger único (`infra/modal-train/ledger.jsonl` con jobs `b9_*`) frente a un `ledger_b9.jsonl` propio.
5. Precios: tramos sin definir (decisión del operador); queda abierto cuándo y con qué datos se definirán.
6. Si la Fase 5 pasa: ¿servicio H100 + YaRN bajo demanda como fallback del `xxl` > 248k, o solo documentar?

## 10. Supuestos sin verificar (cada uno con su gate)

- Que `--kv-cache-dtype fp8` funcione con Gated DeltaNet + LoRA + caché de prefijo en la build `0.1.dev26393+gf247de72b` (preflight de código, G3-FP8).
- Que la caché de prefijo de vLLM acierte con este modelo híbrido (G2-PREFIX).
- La sobrecarga de ~1,9× de la KV efectiva frente a la teórica y que no crezca con la ventana (G2-BOOT, G3-*).
- El modelo de FLOPs de §2 (40 TFLOP/s efectivos en la L4, 200–400 en la H100) y las tasas de decodificación a contexto largo (G2-LAT, G3-*, G5-FIT).
- ~64 GiB de KV libre en una H100 con `gpu-memory-utilization 0.90` (G5-FIT).
- Soporte de YaRN con `mrope_interleaved` en la build (preflight de código, G5-FIT).
- CPU/RAM de los contenedores (2 núcleos + 16 GiB en L4; 4 + 32 GiB en H100) y la reserva de $3 de servido hasta fin de mes (panel de Modal).
- Que el límite de 150 s por petición de Modal no corte un prefill largo en streaming (se mide en G3-262K).

## 11. Verificación

- **Fase 1:** `npm test`, `python -m pytest serving/`, prueba de mutación del JSON; `python3 -m unittest discover -s tests -v` en este repo con la validación
  de `gates.json` (`ladder.gates.validate` devuelve `[]`).
- **Fases 2–5:** preflight gratuito en verde antes de cada `modal run`/`modal deploy`; peor caso ≤ saldo del mes (`modal_budget.credit_check`);
  `modal app stop` y `Tasks = 0` verificados al terminar; gasto real del panel anotado en `actual_usd`; cada gate escribe su veredicto en
  `artifacts/` con las claves de `gates.json`; tras un fallo, parar y anotar en `LECCIONES_GPU_DE_PAGO.md`.
- `git log` muestra el commit de `gates.json` antes del primer artefacto de medición.

## 12. Investigaciones y verificaciones encargadas al agente de handover (CPU, 0 €)

Todo esto se hace **antes** de la primera medición de pago y sus resultados se anotan en este plan (cada punto con su fuente y fecha). Nada de lo siguiente está hecho.

- **R0 · Verificar los gates.** Revisar uno a uno los 24 gates de `gates.json`: que cada umbral sea coherente con el SLO por perfil (§2.1), que el evaluador
  (`b3_5_qwen4_ladder/ladder/gates.py validate`) los acepte, que cada métrica sea medible con lo que producen las sondas planificadas y que las cadenas de puertas
  (`requires`) sean correctas. Proponer correcciones en un commit propio con motivo, antes del primer dato.
- **R1 · TPOT para chat fluido.** Investigar qué TPOT (latencia entre tokens, o su inversa en tokens/s) se considera "chat fluido" en la industria y en la
  literatura de UX (velocidad de lectura humana, los SLO publicados por proveedores y por los *benchmarks* de servido, p. ej. los percentiles p50/p95 de ITL de vLLM,
  Anthropic, OpenAI, Google, Together, Fireworks). Entregar un umbral recomendado con fuentes, y un valor por tier.
- **R2 · TPOT para uso agéntico.** Igual para agentes de código y de herramientas (bucles largos con llamadas a herramientas): qué TPOT y qué TTFT esperan en la industria
  los *harnesses* y los servidores (referencias de *benchmarks* de agentes y de servido de agentes), y cómo se reparte el tiempo (prefill del historial frente a
  decodificación). Entregar un umbral recomendado con fuentes y contrastarlo con el rango objetivo de TTFT de 45 a 120 s.
- **R3 · Economía de la caché de prefijo.** Investigar **cómo se calcula el precio de la caché en la industria y por qué es más barata**: qué parte del coste que se ahorra es
  prefill (cómputo del prompt ya procesado) y qué parte es memoria de KV; cómo fijan el precio de lectura (descuento frente a la entrada) y el de escritura (recargo),
  el TTL, el tamaño mínimo cacheable y el modo (automático o explícito) en Anthropic, OpenAI, Google y DeepSeek, y qué hace vLLM (hash de bloques de KV, `--enable-prefix-caching`).
  Aclarar cómo cambia con un modelo híbrido (*Gated DeltaNet*: además del KV hay un estado recurrente por secuencia). Con nuestros costes medidos (TTFT de la Fase 2),
  derivar **qué peso debería tener el token cacheado** en `calculateBilledCredits` (hoy 0,1) (la comparación con una caché de Workers AI se retira: no existe, 2026-12-20). Salida:
  fórmula, tabla comparativa con fuentes y recomendación, sin cambiar la facturación.
- **R4 · Viabilidad del TTFT de 1 s con 80k.** Confirmar o refutar con cálculo y con fuentes: qué prefill/s exige, qué GPU o configuración lo alcanzaría (caché de prefijo caliente,
  prefill troceado, paralelismo de tensor, H100/H200) y cuánto costaría; proponer una reformulación del SLO de chat si no es alcanzable en frío.

## 13. Resultados de R0 a R4 y de la Fase 1 (agente de handover, 2026-12-19)

> Fuentes web consultadas el **2026-12-19** (búsqueda delegada en un subagente; las URL se citan tal cual y no todas se releyeron a mano: las marcadas **[no releída]** deben comprobarse antes de citarlas fuera de este plan). Lo propio va como **supuesto** o **cálculo propio**.

### R0 · Gates (commit `6674721`, antes de cualquier dato)

`ladder/gates.py validate` → `[]` antes y después; 24 gates; `tests/test_b3_9_gates.py` (5 tests OK) comprueba validez, `requires` hacia atrás, que cada métrica tenga definición y el bloqueo de G3-262K sin G3-128K. Correcciones (ningún umbral cambia):

| Gate / definición | Problema | Corrección |
|---|---|---|
| G3-262K `requires` | Solo pedía G3-FP8, pero su `on_fail` (`max_window_128k`) presupone 128k aprobada | Añadido `G3-128K` |
| G3-128K | Sin restauración de snapshot, aunque la Fase 3b la mide y es requisito de una ventana candidata | `snapshot_restore_s.128k <= 30` |
| G3-262K, TTFT | Clave `ttft_p95_s.warm.262k.base` medida con KV fp8 sin decirlo | `ttft_p95_s.warm.262k.fp8.base` (definida) |
| `tests.failed` | Citaba `npm test` + `pytest`; el gateway usa `tsc`, `vitest` y `unittest` | Comandos reales |
| `estimator.p95_ratio` | Incluía "haystacks de B3.9", que no existen en la Fase 1 (no medible) | Corpus de B3.6 (`gen_pack`), semilla 1234, plantilla de chat |
| `l_max.base` | No la mide ninguna sonda | Se aclara que se deriva de los veredictos de G4-BASE-* |

**Coherencia con §2.1 (sin corregir, decisión del operador):** (a) ningún gate mide el SLO de chat (TTFT 1 s a 80k) ni el de agente; todos los TTFT de G2/G3 son "sin acierto de caché", así que miden el caso de fallo de caché, no el SLO de chat (ver R4); (b) G3-262K admite 180 s, fuera del rango de agente (45–120 s); es un encaje técnico y su `on_pass` no despliega nada; (c) los gates de latencia solo miran ITL p50; R1/R2 recomiendan añadir p95. Propuesta para cuando el operador fije los SLO: añadir `ttft_p95_s.prefix_hit.80k` (≤ 1 s) y `itl_p95_ms` a G2-LAT/G3-*, en un commit propio antes de la Fase 2.

### R1 · TPOT de "chat fluido"

| Fuente | Cifra |
|---|---|
| Brysbaert (2019), *J. Mem. Lang.* 109:104047, resumen en [bps.org.uk](https://www.bps.org.uk/research-digest/most-comprehensive-review-date-finds-average-persons-reading-speed-slower) | Lectura silenciosa adulta: 238 ppm (no ficción) |
| MLPerf Inference, Llama-2-70B **Interactive** ([AMD ROCm blog](https://rocm.blogs.amd.com/artificial-intelligence/mlperf-inference5.1-repro/README.html), [NVIDIA](https://blogs.nvidia.com/blog/blackwell-mlperf-inference/)) | TTFT ≤ 450 ms, TPOT ≤ 40 ms (p99 en MLPerf) |
| MLPerf, Llama-2-70B **Server** ([mlcommons.org](https://mlcommons.org/?p=2670)) | TTFT ≤ 2 s, TPOT ≤ 200 ms |
| MLPerf v5.0, Llama-3.1-405B Server ([NVIDIA](https://developer.nvidia.com/blog/nvidia-blackwell-delivers-massive-performance-leaps-in-mlperf-inference-v5-0)) | TTFT ≤ 6 s, TPOT ≤ 175 ms |
| MLPerf v5.1, Llama-3.1-8B Interactive (tabla de NVIDIA) **[no releída]** | TTFT ≤ 500 ms, TPOT ≤ 30 ms |

Cálculo propio: 238 ppm ≈ 4 palabras/s ≈ 5–6 tok/s (supuesto de 1,3–1,5 tokens/palabra; en español con el tokenizer de Qwen la cifra real sale de G1-EST) → ~170–190 ms/token es el umbral de "más rápido que la lectura".
**Recomendación (supuesto):** chat con TPOT **p50 ≤ 40 ms y p95 ≤ 100 ms** (el p50 es el de MLPerf Interactive; el p95 deja margen bajo el umbral de lectura y el límite Server de 175–200 ms). Por tier: el mismo umbral para todos los tiers servidos en Modal (un solo modelo 4B); los tiers de Workers AI/Nebius no dependen de este plan. El gate actual G2-LAT (ITL p50 ≤ 100 ms) es **más laxo** que esta recomendación.

### R2 · Uso agéntico

| Fuente | Qué dice |
|---|---|
| TraceLab, [arXiv:2606.30560](https://arxiv.org/pdf/2606.30560) **[no releída]** | Trazas de Claude Code/Codex: ~96 % de los tokens de entrada aciertan en caché de prefijo (~97,5 % en pasos con resultado de herramienta, ~84 % tras un turno humano); los fallos vienen de pausas largas |
| XPerf, [arXiv:2608.20370](https://arxiv.org/pdf/2608.20370) **[no releída]** | mini-SWE-agent: ~91 % de acierto con poca carga y < 4 % bajo carga (desalojo); un *timestamp* al inicio del system prompt baja el acierto a < 1 % |
| [arXiv:2608.15127](https://arxiv.org/pdf/2608.15127) **[no releída]** | Caracterización de cargas agénticas: la caché de prefijo es imprescindible |
| Trazas de GitHub Copilot, [Microsoft Research](https://www.microsoft.com/en-us/research/wp-content/uploads/2026/08/ghcp_traces-6.pdf) **[no releída]** | Recomienda caché de KV con afinidad de sesión |

No se encontró una fuente que fije un TTFT/TPOT "esperado" por los *harnesses*, ni un reparto medido prefill/decodificación. **Contraste con 45–120 s (supuesto):** en un bucle de agente cada turno reutiliza > 90 % del prefijo; con caché caliente el prefill por turno es el delta (miles de tokens), así que 45–120 s solo es razonable como cota del **primer turno o de un fallo de caché**; como SLO por turno es demasiado laxo (30 pasos × 45 s = 22 min de espera solo en TTFT). **Recomendación (supuesto):** dos SLO de agente: TTFT con fallo de caché ≤ 45–120 s (el rango del operador) y TTFT con acierto ≤ 2–5 s; TPOT p50 ≤ 50 ms y p95 ≤ 150 ms (la salida de herramientas no la lee una persona en directo).

### R3 · Economía de la caché de prefijo

| Proveedor | Lectura (× entrada) | Escritura | TTL | Mínimo | Modo | Fuente |
|---|---|---|---|---|---|---|
| Anthropic | 0,1× (0,05× en Opus/Sonnet 5.5) | 1,25× (5 min) / 2× (1 h) | 5 min o 1 h, se renueva al usarse | 512–4.096 según modelo | Explícito (`cache_control`) o automático | [prompt-caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) |
| OpenAI (GPT-5.6+) | 0,1× (0,05× en algunos) | 1,25× (30 min) / 2,5× (12 h) | 30 min / 12 h | 1.024 | Automático | [prompt-caching](https://developers.openai.com/api/docs/guides/prompt-caching) |
| Google Gemini | Implícita: 95 % de descuento (Gemini 4), 90 % (3.x Flash) | 1,25× desde el 12-01-2027 | hasta 24 h + 12 h en SSD | 4.096 | Implícito y explícito (con almacenamiento por hora) | [caching](https://aistudio.google.com/docs/caching) |
| DeepSeek | ~0,033× (v4-pro), ~0,02× (flash) | sin recargo | caché en disco | — | Automático | [pricing](https://api-docs.deepseek.com/quick_start/pricing) |
| Workers AI | **Sin precio de entrada cacheada para Qwen**; en los modelos que lo tienen, de ~0,02× a ~0,33× | — | — | — | — | [pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/) |

**Workers AI no tiene caché de prefijo** (confirmado por el operador el 2026-12-20). El "$0,05/M" venía del supuesto de la simulación de SERVING_MATRIX §7 del gateway, no de una fuente; se retira de este plan y de esa simulación.

**vLLM:** caché automática por bloques (`--enable-prefix-caching`): hash(bloque padre, tokens, extras), sha256 por defecto desde v0.11, solo bloques completos ([diseño](https://docs.vllm.ai/en/latest/design/prefix_caching.html)). **Híbridos (Gated DeltaNet):** el gestor híbrido usa un único tamaño de bloque, lo bastante grande para alinear la página de atención con el estado de GDN (544 en Qwen3.5-0.8B, 528 en Qwen3.5-9B, 784 en Qwen3.6-27B; el de 4B no se encontró); con caché de prefijo se usa `mamba_cache_mode=align` y el estado recurrente solo se guarda en fronteras de bloque ([hybrid KV cache manager](https://docs.vllm.ai/en/v0.29.0/design/hybrid_kv_cache_manager/), [LMCache Qwen3.5](https://docs.lmcache.ai/zh_CN/recipes/qwen3_5.html), [vllm#40696](https://github.com/vllm-project/vllm/issues/40696): prompts por debajo de un bloque no aciertan nunca). Consecuencia: los aciertos son por múltiplos de ~500 tokens y G2-PREFIX (sufijo de 64 tokens tras 32k) es medible, pero un prefijo de menos de un bloque no cuenta.

**Por qué es más barata (cálculo propio):** un acierto se salta el prefill del prefijo (≈ 2·P FLOPs por token más la atención cuadrática); lo que cuesta es **memoria de KV mientras dura el TTL**. En Qwen3.5-4B solo 8 de 32 capas guardan KV (32 KiB/token teóricos, ~62 kB efectivos medidos) más un estado de GDN de tamaño fijo por bloque, así que retener 80k tokens ocupa ~5 GB de los 12,69 GiB de KV libre de la L4. El precio de lectura de la industria (0,02–0,1×) refleja "prefill ahorrado menos memoria ocupada"; el recargo de escritura (1,25–2,5×) paga la retención (más cara cuanto más largo el TTL).

**Peso del token cacheado en `calculateBilledCredits` (hoy 0,1).** Fórmula (supuesto): `w = (c_mem · TTL_ocupado + c_resto) / c_prefill`, con `c_prefill` el coste de prefill por token (§6: $0,023/M a ≤ 8k, $0,065/M a 32–128k en la L4; a sustituir por el TTFT de la Fase 2) y `c_mem` el coste de la KV retenida (en Modal, una fracción de la L4 mientras el contenedor vive, ≤ 90 s de `scaledown_window` sin tráfico). Con nuestra configuración el término de memoria es pequeño frente al prefill y la caché se pierde al escalar a cero, así que **el coste propio de un acierto en Modal está por debajo de 0,1×**. **Recomendación: mantener 0,1** (en el extremo alto del rango 0,02–0,1× de la industria, igual que Anthropic y OpenAI) hasta medir G2-PREFIX y la tasa de aciertos real. No se cambia la facturación.

### R4 · ¿TTFT de 1 s con 80.000 tokens en caliente?

Cálculo propio (modelo de §2, sin caché): 2·P·n = 2 × 4·10⁹ × 8·10⁴ = 6,4·10¹⁴ FLOPs; atención causal de 8 capas ≈ 4,2·10¹⁴ FLOPs; total ≈ 1,06·10¹⁵. L4 al 100 % de MFU ≈ 6 s; con un MFU realista del 33–50 % (supuesto), **12–19 s** (§2.1 estimaba ~19 s). H100 (989 TFLOPS bf16 denso según la [ficha de NVIDIA](https://www.nvidia.com/en-us/data-center/h100/)): ~1,1 s ideal, **2–4 s** realista. No se encontró ninguna medida publicada de prefill a 80k para un modelo de ~4B en L4/H100; la más cercana: [vLLM, KV fp8](https://vllm.ai/blog/fp8-kvcache) (Llama-3.1-8B en H100, TTFT hasta ~125k tokens, solo en una figura).

**Conclusión:** **refutado** si "en caliente" solo significa contenedor activo: en la L4 falta un orden de magnitud (≈ 80.000 tok/s de prefill necesarios frente a ~4.000–6.500 estimados) y ni una H100 sin caché llega a 1 s. Paralelismo de tensor no aplica a un 4B en una sola L4, y el prefill troceado reparte el prefill, no lo acorta. **Solo es alcanzable con la caché de prefijo poblada**: el TTFT es entonces el prefill del delta (cientos a pocos miles de tokens, más el redondeo al bloque de ~500 tokens), ≪ 1 s según el mismo modelo. Por tanto, **"en caliente" debe exigir además la caché de prefijo poblada** para este SLO.

**Reformulación propuesta del SLO de chat (para que decida el operador):** (1) TTFT **p95 ≤ 1 s con acierto de caché** (prefijo ya visto, delta ≤ 2k tokens); (2) TTFT con fallo de caché a 80k como SLO aparte: el que mida la Fase 2/3 (estimación 12–19 s en la L4); (3) publicar la tasa de acierto de caché, que es la que decide la experiencia.

### Fase 1 (gateway, rama `feat/context-window-single-source` sobre `chore/tech-debt-serving`)

- **G1-PARITY: aprobado.** `window.mismatches = 0`, `safe_limit.mismatches = 0`, `tests.failed = 0`: `npx tsc --noEmit` sin errores; `npx vitest run` 77 ficheros, **859 tests OK, 1 omitido**; `python -m unittest discover -s serving -p "test_*.py"` **7 tests OK**. Prueba de mutación: con `max_model_len = 8000` fallan 2 tests de vitest (valores fijados y literales) y 1 de Python; restaurado a 8.192.
- **Comprobación de la reserva:** **hoy podía fallar.** `resolveUpstreamMaxTokens` sube `max_tokens` a ≥ 4.096, así que un prompt de ~6.600 tokens pedía 10.700 > 8.192 y vLLM habría rechazado la petición. El gateway ahora recorta (`selfHostedMaxTokens`) a `ventana − prompt estimado`; con prompts cortos no cambia nada.
- **G1-EST: no aprobado.** p95 de tokens reales / `estimatePromptTokens` = **1,586** (umbral ≤ 1,15) en 500 prompts de `gen_pack.jsonl` (semilla 1234), con plantilla de chat; p50 1,056; máx. 2,170. Solo el contenido (sin plantilla): p95 1,484. Por longitud: p95 1,695 con ≥ 256 tokens reales (n = 120), 1,263 con ≥ 512 (n = 78) y **1,049 con ≥ 1.000 (n = 40)**. La plantilla añade un coste fijo que pesa en prompts cortos, y `mmlu_prox_es` (p95 1,98) es el peor dominio. Control cruzado: vLLM de producción cuenta exactamente 2 tokens más en los 500 ítems. Artefacto: [`artifacts/g1_est.json`](artifacts/g1_est.json), script [`scripts/estimator_error.py`](scripts/estimator_error.py).
  - **Consecuencia según el gate:** `safe_limit = floor(6.656 / 1,586) = 4.196`. **No se aplica**, porque la Fase 1 es "sin cambio funcional" y es una decisión del operador. Alternativas: aplicar el `on_fail`; un margen absoluto más uno proporcional, dado que con prompts largos el error es ~5 %; o contar con el tokenizer real. Mientras tanto, un prompt de 6.656 tokens estimados puede medir más de la ventana. El recorte de `max_tokens` usa la misma estimación y no lo evita del todo: vLLM devolvería un error 400.

### Decisiones del operador (2026-12-20)

1. **G1-EST:** contar con el **tokenizer real** en lugar de `estimatePromptTokens` para decidir qué va a Modal y el recorte de `max_tokens` (diseño en curso en el gateway; no se aplica el `on_fail` proporcional).
2. **SLO por perfil:** aceptados (§2.1). G2-LAT y G3-128K los incorporan en commit propio antes de la Fase 2; los gates quedan aprobados y congelados con ese commit.
3. **Workers AI no tiene caché de prefijo** y el plan es salir de Workers AI: se retiran del plan las referencias a una caché de Workers AI.
4. **Fase 2 aprobada** (sonda a 32k en la L4, peor caso del plan $1,93).

**¿Cómo se "puebla" la caché del chat? (respuesta a la pregunta del operador).** No hace falta precargar nada: así lo hacen Anthropic, OpenAI, Google y DeepSeek (§13 R3) y así funciona `--enable-prefix-caching` de vLLM, que **ya está activo** en producción. La caché se llena sola con el tráfico: la primera petición que trae un prefijo lo procesa entero (fallo de caché) y deja sus bloques de KV en la GPU; cualquier petición posterior que empiece por los mismos tokens los reutiliza. En la práctica hay dos fuentes de acierto:
- **El historial de la propia conversación:** el turno *n+1* repite literalmente los mensajes 1…*n*, así que en un chat largo (los 80k del SLO) solo se procesa el mensaje nuevo. Es el caso del SLO de chat y el ~90-96 % de acierto que miden las trazas de agentes (§13 R2).
- **Los system prompts compartidos** (los de nuestros perfiles, las herramientas de un agente): el primer usuario paga el fallo y el resto acierta mientras siga en la GPU. Precalentarlos al arrancar (como ya se precalienta `base` y los LoRA en el snapshot) es una optimización opcional, no un requisito.

Lo que sí exige es: (a) que el prefijo sea **byte a byte idéntico** (nada de *timestamps* ni identificadores al inicio del system prompt: §13 R2, XPerf); (b) que la conversación vuelva a **la misma réplica** (hoy `max_containers=1`, así que se cumple); y (c) que el contenedor siga vivo (`scaledown_window=90`: una pausa de más de 90 s sin tráfico pierde la caché, como el TTL de 5 min de Anthropic). Un primer mensaje de 80k nunca visto (p. ej. un documento pegado) **no** tiene TTFT de 1 s en ningún proveedor; ese caso es el TTFT con fallo de caché, que se mide aparte.

### Fase 2 · resultados (2026-12-20, `artifacts/probe_32k.json`, veredictos en `artifacts/g2_verdicts.json`)

App aislada `b3-9-long-context-probe`, parada al terminar (`stopped`, 0 tareas). Pared del cliente 871 s; L4 a 32k con los flags de producción y una referencia a 8k en otra L4 en paralelo. `actual_usd` pendiente del panel.

| Gate | Veredicto | Medidas |
|---|---|---|
| G2-BOOT | **aprobado** | arranque sin snapshot 326,5 s (≤ 480); snapshot OK; 3 restauraciones 19,25 / 18,59 / 19,27 s, media 19,04 s (≤ 30); `kv_tokens.32k` **317.750** (≥ 185.685; a 8k, 218.453: esta build amplía la KV en caliente, "Extended KV cache to 640 blocks (11,25 GiB)") |
| G2-PARITY | **aprobado** | top-1 igual 50/50, \|Δlogprob\| medio 0,0000, los LoRA cambian el top-5 |
| G2-PREFIX | **aprobado** | 2.ª petición con el mismo prefijo de 32k: 0,095 s frente a 5,48 s (ratio 0,017) |
| G2-LAT | **NO aprobado** (`keep_8k`) | Todo pasa salvo `ttft_p95_s.prefix_hit.32k.base` = **4,51 s** (> 1 s). Fallo de caché: TTFT p95 5,48 s base / 6,41 s LoRA (≤ 20). TPOT p50 27,6 / 31,2 ms y p95 28,0 / 31,8 ms (≤ 40 / ≤ 100) |

**Por qué falla G2-LAT.** Tras la petición que puebla la caché (prefijo de 30.448 tokens más un sufijo de 2.048), el **primer** acierto no acertó: 5,50 s, el mismo tiempo que un prefill completo. Los cuatro siguientes sí, con **0,55-0,56 s** cada uno, que cumple el SLO. El p95 de los cinco recoge ese fallo. En la prueba de G2-PREFIX (sufijo de 64 tokens, menor que un bloque) la reutilización sí funcionó a la primera. **Hipótesis (sin verificar):** en este modelo híbrido, vLLM (`mamba_cache_mode=align`) solo guarda el estado de Gated DeltaNet en ciertos puntos alineados a bloque. Cuando el sufijo nuevo es mayor que un bloque, la primera petición no deja ese estado en la frontera del prefijo compartido, y la siguiente sí. En un chat (turno n+1 = turno n + respuesta + mensaje nuevo), esto puede hacer que **cada turno falle una vez** antes de acertar. Hay que confirmarlo leyendo el código de vLLM en el commit de la imagen (gratis) antes de la Fase 3. El veredicto no se toca: el umbral está congelado.

Diagnóstico de concurrencia a 16k (base): TTFT p95 de 2,40 / 4,88 / 10,00 s y 28,8 / 42,6 / 55,8 tok/s agregados con 1 / 2 / 4 peticiones. Prefill a 32k: ~5.900 tok/s, 6,4 veces más lento que lo que pedía el TTFT de 1 s a 80k sin caché (R4 confirmado).

### Fase 2 · por qué falló el primer acierto (lectura del código de la imagen, 2026-12-20)

El commit `f247de72b` no está en el GitHub público de vLLM (es una build de desarrollo). El código se extrajo de la propia imagen con una función de CPU de Modal (`vllm 0.1.dev26393+gf247de72b`: `vllm/config/cache.py`, `vllm/v1/core/single_type_kv_cache_manager.py`, clase `MambaManager`).

- `CacheConfig.prefix_cache_retention_interval` vale **0 por defecto**. Según su docstring, con 0 "se retienen solo los checkpoints semánticos, incluidos el último *replay boundary* y las uniones de prefijo compartido". Con un valor positivo se retienen además checkpoints periódicos (múltiplo del tamaño de bloque); con `None`, todos (denso).
- `MambaManager.reachable_block_mask`: con retención dispersa, el estado de Gated DeltaNet de un bloque solo se guarda si es el *replay boundary* (fin del prompt anterior) o una **unión de prefijo compartido**, que se descubre cuando llega una segunda petición que diverge de la primera (estilo Marconi). Además, `cache_blocks_on_free` guarda al terminar el último estado cruzado en la decodificación.
- **Esto explica la medida exactamente.** La petición que puebla guarda su estado al final del prompt, dentro de su propio sufijo, pero no en la frontera del prefijo común, que aún nadie conocía. La 1.ª "hermana" no encuentra estado en esa frontera, recalcula todo (5,50 s) y registra la unión. Las siguientes aciertan (0,55 s). En G2-PREFIX el sufijo de 64 tokens es menor que un bloque, así que la frontera alineada del prefijo coincide con el *replay boundary* de la primera petición y acierta a la primera (0,095 s).
- **Consecuencia para el chat (inferencia propia, sin medir):** el turno *n+1* de una conversación extiende el turno *n*, no es una hermana. Reutiliza el *replay boundary* y el estado guardado al terminar la decodificación, así que debería acertar a la primera, salvo que la plantilla de chat reescriba la respuesta anterior. Las de Qwen quitan el bloque `<think>` del historial: entonces el acierto llega hasta el final del prompt anterior y se recalculan la respuesta y el mensaje nuevo. Las "hermanas" (mismo system prompt, usuarios distintos) fallan una vez por unión y luego aciertan. El caso que midió G2-LAT es el de las hermanas, el peor.
- **Palanca sin cambiar el modelo:** `--prefix-cache-retention-interval <múltiplo del bloque>` guarda checkpoints periódicos, de modo que la 1.ª hermana acierta hasta el último múltiplo. A cambio ocupa un estado de GDN por checkpoint (supuesto: unas decenas de MB por checkpoint para 24 capas GDN; hay que medirlo).

El veredicto de G2-LAT (`keep_8k`) se mantiene tal como se preregistró. Para seguir hacen falta una decisión del operador y un gate nuevo definido **antes** de medir: (a) TTFT de chat multiturno real (continuación) y (b) TTFT de hermanas con `--prefix-cache-retention-interval`. Sería una sonda corta en la L4 (estimación: unos $0,25 y 15 min).

### Fase 2 · qué dice la concurrencia sobre el *goodput* (diagnóstico, 16k, sin caché)

| Concurrencia | TTFT p95 | Tokens de salida/s agregados (pared con prefill incluido) |
|---:|---:|---:|
| 1 | 2,40 s | 28,8 |
| 2 | 4,88 s | 42,6 |
| 4 | 10,00 s | 55,8 |

- **El prefill se serializa.** El TTFT crece de forma lineal (≈ c × 2,4 s): 4 × 16k = 64k tokens en ~10 s son ~6.500 tok/s, el mismo ritmo que una sola petición. La L4 no hace los prefills más rápido en paralelo: los encola. Prefill útil de la L4 a 16-32k: **~6.000-6.800 tokens no cacheados por segundo en total**, para todos los usuarios.
- **Consecuencia para el *goodput* (supuesto, a validar con carga real):** el recurso escaso son los tokens de prompt **no cacheados** por segundo, no la decodificación. Con el SLO de agente (TTFT sin caché ≤ 45-120 s, o ≤ 20 s a 32k en G2-LAT) caben unos 3 prefills fríos de 32k a la vez para 20 s, o unos 8-20 para 45-120 s. Para el chat (TTFT ≤ 1 s) solo caben los aciertos de caché más unos 6.000 tokens nuevos por segundo entre todos. El *goodput* depende casi por completo de la **tasa de acierto de caché**: con un 90 % de acierto (trazas de agentes, §13 R2), la L4 sostendría unos 60.000 tokens de prompt por segundo en total.
- **Lo que esta prueba no mide:** cuánto empeora el TPOT de quien ya está decodificando cuando entra un prefill nuevo (el prefill troceado intercala ambos), ni el rendimiento de decodificación con muchas secuencias (los 646 tok/s por lotes de B3.6). Una prueba de *goodput* de verdad necesita carga mixta con aciertos y fallos, que encaja en TD-3.

### Fase 2b · resultados (2026-12-20, `artifacts/probe_32k_cache.json`)

| Gate | Veredicto | Medidas |
|---|---|---|
| **G2-CHAT** | **aprobado** (`chat_continuation_ok`) | 5 conversaciones con la configuración de producción (system de ~2k tokens + documento de ~24k, `/v1/chat/completions`, `enable_thinking=false`). Turno 1, con la caché vacía: TTFT de 3,70 a 3,76 s (~23.800 tokens). Turnos 2 y 3 (24.100-24.450 tokens): TTFT de **0,18 a 0,26 s, p95 0,254 s** (≤ 1 s). La continuación acierta a la primera, como predecía la lectura del código. |
| **G2-SIBLING-RET** | **incompleto** | El arranque con `--prefix-cache-retention-interval 2048` falló ("Engine core initialization failed"). La causa raíz no quedó en la cola del log capturada, así que no se pudo deducir el múltiplo del bloque para el reintento. Se ha parado tras el fallo (AGENTS.md §5.10): el reintento necesita OK. El código ya extrae las líneas `Error:` del log completo. |

Control con la configuración de producción (hermanas): 5,44 / 0,55 / 0,55 / 0,54 / 0,55 s. Reproduce G2-LAT (p95 4,46 s): el fallo afecta solo a la 1.ª hermana. `kv_tokens.32k` = 317.750 de nuevo.

**Lectura conjunta:**
- El SLO de chat (TTFT ≤ 1 s con caché) **se cumple en el caso real**, el de continuar una conversación, con la configuración actual.
- El SLO **no** se cumple para la primera petición que diverge de un prefijo compartido, por ejemplo el mismo system prompt de otro usuario: esa paga un prefill completo, una vez por cada unión.
- G2-LAT sigue fallado (`keep_8k`) tal como se preregistró. Si se sube la ventana a 32k pese a ese fallo, sabiendo que solo afecta a las hermanas, decide el operador.

### Fase 2c · G2-SIBLING-RET (2026-12-20, `artifacts/probe_32k_retention.json`)

- El primer arranque con `--prefix-cache-retention-interval 2048` lo rechazó vLLM porque el valor no es múltiplo del bloque del planificador. La sonda leyó el bloque del mensaje de error y rearrancó con **2.304**, el múltiplo inmediatamente superior. Así que el bloque es 768, 1.152 o 2.304: el artefacto solo guardó los últimos 600 caracteres del error. Esto también explica el fallo de la Fase 2b: era el mismo rechazo, pero la causa no llegó a la parte del log que se capturaba.
- **G2-SIBLING-RET: aprobado** (`propose_retention_interval`). Hermanas tras poblar la caché: 1,04 / 0,55 / 0,55 / 0,55 / 0,56 s, **p95 0,942 s** (≤ 1). `kv_tokens.32k.ret` = 317.750, igual que sin la opción: no se ve coste de memoria en la KV reservada. La 1.ª hermana pasa de 5,44 s a 1,04 s porque solo recalcula desde el último checkpoint (≤ 2.304 tokens) más su sufijo de 2.048.
- **Propuesta (necesita OK aparte, producción):** añadir `--prefix-cache-retention-interval 2304` a `build_vllm_cmd` del gateway **si y cuando** se suba la ventana. A 8k casi no aporta, porque los prefijos son cortos. Riesgo no medido: la ocupación real de estados de GDN bajo carga (los checkpoints compiten con la KV en el mismo pool).

### Fase 3 · decisiones del operador y diseño (2026-12-20, ANTES de cualquier dato de la Fase 3)

**Decisiones del operador:**
- Fase 3 aprobada (peor caso del plan: $3,86).
- Objetivo de producto: ofrecer como mínimo la ventana del modelo base (262k). Nadie llena la ventana en la primera llamada: el contexto crece turno a turno. Un TTFT en frío de una primera llamada de 8-10k es aceptable.
- Prefill y concurrencia "hay que optimizarlos del todo": trocear los prefills largos para que 4 grandes no se bloqueen, y que un agente que comparte prefijo con otro reutilice lo ya calculado.
- Multi-LoRA se prueba. Si la L4 no da, se sigue en L4 y se documenta qué GPU sí daría.
- El gateway se toca al final, con un único despliegue cuando todo funcione. Lo administrativo y B3.5 se dejan para después.

**Lectura del código de vLLM de la imagen (función CPU, 0 €, `vllm 0.1.dev26393+gf247de72b`):**
- `engine/arg_utils.py`: en GPU de menos de 70 GiB (la L4) el servidor OpenAI usa por defecto `max_num_batched_tokens = 2048`. Explica el prefill serializado de la Fase 2: la primera petición en curso consume el presupuesto de 2.048 tokens de cada paso y las demás esperan.
- `config/scheduler.py` y `v1/core/sched/scheduler.py`: `--long-prefill-token-threshold N` limita los tokens de prefill por petición y paso cuando hay más de una petición, y `--long-prefill-token-threshold-adaptive` lo eleva a la parte justa del presupuesto. Es el troceo con intercalado que pide el operador.
- `config/cache.py`: `--enable-mamba-shared-prefix-checkpoint` registra un punto de control de GDN en la unión de prefijos compartidos (alternativa a la retención periódica, posiblemente más barata en memoria). Existe también `use_replayssm` (decodificación de GDN): queda fuera de esta fase.
- Preflight (a) de la Fase 3: el estado de GDN usa `mamba_cache_dtype` / `mamba_ssm_cache_dtype` (`layers/mamba/mamba_utils.py`, recurrente en fp32 por defecto), independiente de `--kv-cache-dtype`. El KV fp8 solo afecta a las 8 capas de atención. (b) y (c) quedan para antes de 3c.
- **Supuesto a medir:** intercalar no es gratis para el prefijo compartido. Si 4 agentes con el mismo system llegan a la vez y se intercalan, los 4 calculan el prefijo en paralelo y no se reutiliza. Con serialización, el segundo encuentra en caché los trozos ya calculados (si hay punto de control de GDN). Por eso se miden las dos cosas.

**Fase 3-pre (`b9_phase3pre_sched`, 4 L4 en paralelo a 64k, peor caso $0,97):** variantes `prod`, `mnbt8k`, `fair` y `junction` (ver el job). Escenarios por variante: prefill de 32k en solitario, ITL a 8k, 5 hermanas a 32k, 4 agentes distintos de 24k a la vez, 4 agentes con 16k compartidos más 8k propios a la vez (con `cached_tokens`), 3 chats calientes de 24k que reciben un turno 0,5 s después de que entra un agente frío de 48k, y base + 2 LoRA de 16k a la vez.

**Regla de elección preregistrada (`choose_variant`):** son elegibles las variantes con ITL p50 a 8k ≤ 40 ms y hermanas p95 ≤ 1 s. Se elige la de menor TTFT p95 de chat bajo carga. Si otra queda a menos del 10 % de esa, desempata el menor TTFT p95 de 4 agentes distintos. Si ninguna es elegible, se para y se consulta al operador.

**Después:** 3a (64k) y 3b (128k) con la variante elegida y `--enable-prompt-tokens-details`; 3b mide además G3-GROW. Luego 3c/3d (fp8). Presupuesto: 3-pre $0,97 + 3a $0,72 + 3b $0,72 + 3c/d $1,45 = $3,86, sin reserva: cualquier relanzamiento pide un OK nuevo.

**Cambios en los gates (commit propio, antes del dato):** G3-64K requiere G2-BOOT, G2-PARITY, G2-PREFIX, G2-CHAT y G2-SIBLING-RET en lugar de G2-LAT (el veredicto de G2-LAT no se toca). Nuevo G3-GROW: TTFT p95 ≤ 5 s (agente con caché, R2) y `cached_ratio` ≥ 0,9 en una conversación que crece de 8k a 128k a golpes de 4k. Ningún umbral existente cambia.

### Fase 3-pre · resultados (2026-12-20, `artifacts/probe_sched.json`)

Pared 390 s, 4 L4 en paralelo (unos 26 min de L4 en total; coste real pendiente del panel). Ninguna variante falló al arrancar; el intervalo 2304 lo aceptaron todas.

| Variante | KV (tokens) | Prefill 32k solo | ITL p50 8k | 1.ª hermana | 4 distintos 24k (TTFT) | 4 con 16k compartidos (TTFT) | Chat caliente bajo agente frío de 48k |
|---|---:|---:|---:|---:|---|---|---:|
| **prod** | 341.000 | 5,41 s | 24,4 ms | 1,07 s | 4,2 / 8,3 / 12,3 / 16,3 s | 4,3 / 6,0 / 7,7 / 9,2 s | **9,3 s** |
| mnbt8k | 315.425 | 5,55 s | 24,5 ms | 3,14 s | 5,2 / 9,2 / 13,4 / 16,5 s | 5,5 / 7,0 / 8,5 / 8,8 s | 9,5 s |
| fair | 315.425 | 5,49 s | 24,4 ms | 3,13 s | 12-16 s (todas) | 9,8 s (todas) | **2,74 s** |
| junction | 341.000 | 5,38 s | 24,3 ms | 5,48 s | 4,1 / 8,1 / 12,2 / 16,1 s | 4,2 / 8,2 / 9,8 / 11,2 s | 9,2 s |

- **Regla preregistrada: elige `prod`**, la única elegible, porque `mnbt8k` y `fair` fallan en la 1.ª hermana (3,1 s, más de 1 s) y `junction` también (5,5 s).
- **Troceo intercalado (`fair`):** hace exactamente lo que pedía el operador para el chat. Un turno de chat que llega mientras entra un agente de 48k pasa de 9,3 s a 2,7 s. A cambio: (1) los agentes grandes terminan todos a la vez y más tarde (4 × 24k: todos a 12-16 s en lugar de escalonados desde 4 s); (2) con prefijo compartido no se reutiliza (los 4 tardan 9,8 s); (3) la 1.ª hermana empeora. **Hipótesis sin verificar:** los puntos de control de GDN solo se guardan en fronteras de paso, y con trozos de 8.192 no coinciden con la frontera del prefijo compartido.
- **Prefijo compartido con serialización (`prod`):** funciona como proponía el operador. Las peticiones 2.ª-4.ª encuentran en caché 13.824-16.128 de los 16.384 tokens del prefijo que calculó la 1.ª.
- **Multi-LoRA en la L4:** base y los 2 LoRA a 16k a la vez decodifican a ~35 ms/token cada uno (≤ 40); el prefill se reparte en cola igual que con base sola. KV con retención: 341.000 tokens (Fase 2 sin `--enable-prompt-tokens-details`: 317.750; la diferencia no está explicada).
- **Pendiente (necesita OK, no hay reserva):** una variante que junte las dos cosas. `fair` para los chats, con un intervalo de retención alineado a los trozos (p. ej. 8.192 / 2.048) para recuperar la 1.ª hermana, y medir si se mantiene la reutilización del prefijo compartido. Otra vía, que se resuelve en el gateway sin coste de GPU: enviar primero una petición con el prefijo compartido y soltar las demás cuando termine.
- La Fase 3a/3b sigue con `prod`, como dice la regla.

### Fase 3-pre2 · troceo alineado (OK del operador 2026-12-20, diseño ANTES del dato)

- **Motivo:** en `v1/core/sched/scheduler.py` (`_mamba_block_aligned_split`), el estado de GDN reutilizable se escribe al final de cada trozo, y los finales de trozo tienen que caer en bloque. Con `fair` (trozo de 2.048, adaptativo y presupuesto de 8.192), los trozos no coinciden con el bloque. Es la causa probable, sin verificar, de que empeorase la 1.ª hermana.
- **Variantes:**
  - `fair-a2304`: `--max-num-batched-tokens 9216 --long-prefill-token-threshold 2304` más retención 2304, sin modo adaptativo.
  - `fair-a4608`: igual, pero con un umbral de trozo de 4.608.
  - `prod`: control del mismo día.
  - 2304 es múltiplo de los tres candidatos a bloque. La sonda guarda las líneas del log sobre el bloque.
- **Regla:** la misma de la Fase 3-pre (`choose_variant`). Si gana una variante alineada, 3b (128k + G3-GROW) se hace con ella. La 3a, en curso con `prod`, no se repite.
- **Si ninguna alineada es elegible:** sonda de arranque de SGLang con Qwen3.5-4B en la L4, con su propio gate previo y un OK aparte.

### Fase 3a · G3-64K (2026-12-20, `artifacts/probe_64k.json`, variante `prod`)

- **G3-64K: aprobado** (`window_candidate_64k`). Arranque en frío 118 s (con la caché de compilación caliente). Restauración de snapshot 16,7 / 16,2 / 14,2 s (media 15,7 s, sin NaN). KV 341.000 tokens. TTFT p95 sin caché a 64k: 14,1 s (base) / 15,9 s (LoRA), con límite de 40 s.
- Paridad con 8k: 50/50, Δ 0. `lora_differs` = 1. `prefix_hit_ratio.64k` = 0,008. 5 hermanas a 64k: p95 0,94 s.
- ITL p50 / p95 a 64k: 31,9 / 34,2 ms (base) y 35,7 / 38,1 ms (LoRA). Por debajo de 40 / 100 en todas las longitudes.
- TTFT sin caché: 1,08 / 2,41 / 5,62 / 14,1 s a 8k / 16k / 32k / 64k. De 32k a 64k crece ×2,5: la atención empieza a pesar.
- **Crecimiento incremental hasta 64k** (2 conversaciones, +4.170 tokens por turno): TTFT de los turnos 2..14 entre 0,73 y 1,38 s (p95 1,35 s). Cada turno reutiliza todo el prompt anterior. `cached_tokens` sale siempre en múltiplos de 576 (7.488 = 13 × 576…), así que el bloque de hash es probablemente 576 y 2304 = 4 × 576.
- **Aviso sobre G3-GROW, gate congelado y sin dato a 128k:** `cached_ratio` medio a 64k = 0,848. No se debe a fallos de caché. La métrica divide por el prompt **entero**, que incluye los ~4k tokens nuevos de cada turno, y en los primeros turnos esos 4k pesan mucho (7.488 / 12.187 = 0,61). A 128k la media rondará 0,9 por pura aritmética (supuesto). La métrica no mide lo que pretendía: que se reutilice todo el prompt anterior. No se cambia sin decisión del operador.

### Fase 3-pre2 · resultados (2026-12-20, `artifacts/probe_sched_aligned.json`)

Bloque confirmado en el log de vLLM: *"Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size"*; 2304 = 4 × 576.

| Variante | KV | 1.ª hermana | Chat caliente bajo agente frío de 48k | 4 distintos 24k | 4 con 16k compartidos (TTFT, cached) |
|---|---:|---:|---:|---|---|
| **fair-a2304** | 311.162 | 0,98 s | **3,20 s** | 11-16 s (todos juntos) | 8,4 s los 4; 3 de 4 con 16.128 de caché |
| fair-a4608 | 311.162 | 0,99 s | 3,68 s | 7 / 10 / 14 / 16 s | 6,6 / 6,6 / 9,0 / 9,0 s; 13.824-16.128 de caché |
| prod (control) | 341.000 | 1,05 s | 9,27 s | 4 / 8 / 12 / 16 s | 4,3 / 6,0 / 7,6 / 9,1 s; 13.824-16.128 de caché |

- **Regla preregistrada: elige `fair-a2304`.** Las tres variantes son elegibles. `fair-a2304` da el menor TTFT de chat bajo carga y ninguna otra queda a menos del 10 %.
- **Alinear el troceo funcionó.** Con trozos múltiplos del bloque, la 1.ª hermana vuelve a acertar (0,98 s frente a 3,1 s con `fair`). El prefijo compartido se reutiliza aunque las 4 peticiones lleguen a la vez: 16.128 tokens de caché en 3 de 4.
- **Coste de `fair-a2304`:** la KV baja de 341.000 a 311.162 tokens (unos 30.000 menos, por el presupuesto de 9.216 tokens por paso). Los agentes fríos simultáneos dejan de escalonarse y terminan todos hacia los 11-16 s, en lugar de 4 / 8 / 12 / 16 s. El total no cambia: el prefill de la L4 es el mismo, solo se reparte de otra forma.
- La Fase 3b (128k + G3-GROW) usará `fair-a2304`.
- **Decisión del operador (2026-12-20, antes de la 3b):** G3-GROW se queda como está. Si falla por la aritmética del ratio, se explica con los datos por turno sin cambiar el veredicto.

### Fase 3b · G3-128K y G3-GROW (2026-12-20, `artifacts/probe_128k.json`, variante `fair-a2304`)

- **G3-128K: fallado** (`max_window_64k`), solo por `itl_p50_ms.128k.base` = **40,30 ms** (≤ 40). El resto de checks pasa:
  - arranque 148 s;
  - restauraciones 16,5 / 10,5 / 14,7 s (media 13,9);
  - KV 322.979;
  - TTFT p95 sin caché a 128k: 39,0 s (base) / 43,0 s (LoRA), con límite de 60;
  - **chat a 80k con caché: 0,76 s** (≤ 1);
  - ITL p95 40,9 ms.
  
  El veredicto no se toca.
- **G3-GROW: bloqueado** por G3-128K, así que no hay veredicto. Sus checks, informados sin decidir: TTFT p95 2,03 s (≤ 5) y `cached_ratio` 0,9055 (≥ 0,9). Los 58 de 58 turnos reutilizaron todo el prompt anterior menos como mucho un bloque de 576. Los turnos de 100-129k tardan 1,8-2,1 s.
- **ITL según la longitud (base):** 24,3 / 25,5 / 27,7 / 31,9 / 40,3 ms a 8k / 16k / 32k / 64k / 128k (con LoRA, 44,0 ms a 128k). La decodificación lee todo el KV de las 8 capas de atención en cada token, así que crece con el contexto. **Hipótesis a medir en 3c:** el KV en fp8 reduce a la mitad esa lectura y debería bajar el ITL a 128k.
- **Hermanas a 128k:** la 1.ª vuelve a fallar (5,04 s; las siguientes, 1,14 s), aunque a 32k y 64k acertaba con la retención. Sin explicar. Diagnóstico sin gate.
- Paridad con 8k: 50/50, Δ 0. `lora_differs` = 1. Concurrencia de 4 × 16k distintos: TTFT p95 10,1 s, igual que en la Fase 2.
- **Consecuencias según la cadena preregistrada:** G3-262K queda bloqueado (requiere G3-128K). G3-FP8 solo requiere G3-64K, así que sigue siendo ejecutable. La ventana candidata queda en 64k.

### Los 5 s de la 1.ª hermana a 128k: causa (lectura de código, 0 €)

- **Qué pasa:** con `fair-a2304`, el umbral de troceo (2.304) solo se aplica cuando hay más de una petición. Lo dice `v1/core/sched/scheduler.py`: *"When it is the only request there is nobody to starve, so let it use the whole budget"*. Una petición sola avanza en trozos de 9.216, que es todo el presupuesto.
- **Por qué importa:** el estado de GDN reutilizable se escribe al **final de cada trozo** (`_mamba_block_aligned_split`). La retención (`MambaManager`, máscara por segmentos de 2.304) solo puede conservar estados que existan. Por tanto, una petición sola deja un punto de control **cada 9.216 tokens**, no cada 2.304.
- **Cuadra con los datos:**
  - A 128k el prefijo compartido mide 128.752 tokens. El último punto de control está en 119.808 (13 × 9.216), así que la 1.ª hermana recalcula ~8.900 + 2.048 tokens. A esa profundidad (~2.000-2.600 tok/s según la curva de TTFT) son ~5 s, que es lo medido (5,04 s).
  - A 32k (prefijo de 30.448) el punto anterior es 27.648, así que recalcula ~4.800 tokens. A esa profundidad, más rápida, salen ~0,7-1 s, y aprobó (0,98 s).
  - Las siguientes hermanas aciertan porque vLLM registra la unión de prefijos que vio la primera.
- **Estado:** hipótesis compatible con el código y con las cifras, **sin verificar con una medida**.
- **Arreglos posibles, sin medir y con OK aparte:**
  - (a) Bajar `--max-num-batched-tokens` a 4.608. El hueco máximo baja a la mitad, y en `prod` (2.048) el prefill en solitario no fue más lento.
  - (b) Bajarlo a 2.304, que da un punto cada 2.304, pero se pierde el intercalado con el chat.
  - (c) Aceptarlo. Solo afecta a la 1.ª petición que diverge de un prefijo largo compartido, y a 128k sin caché sería de 39 s.

### Fase 3c · diseño (OK del operador 2026-12-20, ANTES del dato)

- Dos L4 a 128k con `fair-a2304`: KV bf16 (`auto`) y KV fp8. Se mide G3-FP8, tal como estaba preregistrado, y el nuevo **G3-128K-FP8**: los umbrales de G3-128K, sin snapshot, que será requisito aparte antes de producción. G3-128K (bf16) sigue fallado.
- Los 400 ítems cortos son headqa_es + medmcqa de `gen_pack.jsonl` (semilla 1234). La letra se extrae con `score_gen.extract_mc_letter` y el IC sale del bootstrap pareado estratificado de `ladder/paired_stats.py`.
- **Hipótesis:** el KV en fp8 reduce a la mitad la lectura de atención por token y baja el ITL a 128k por debajo de 40 ms.
- G3-262K sigue bloqueado: requiere G3-128K.

### Fase 3c · primer intento (2026-12-20, `artifacts/probe_128k_fp8_try1.json`)

- **Brazo bf16: completo.** KV 322.979; respondió los 400 ítems en 7,9 s.
- **Brazo fp8: no arrancó.** vLLM: *"prefix_cache_retention_interval (2304) must be … a multiple of scheduler_block_size (1088)"*. Con KV fp8 la página de atención se reduce a la mitad y vLLM sube el bloque de atención a 1.088 tokens para igualar la página de Mamba. No es una incompatibilidad de fp8: la variante tiene que alinearse a 1.088.
- **Sin veredicto de G3-FP8 ni de G3-128K-FP8.** Se corrigen dos cosas antes del dato fp8:
  - El brazo fp8 usa `fair-fp8` (retención 2.176, trozo 2.176, presupuesto 8.704: el mismo diseño en múltiplos de 1.088).
  - El detector de avisos de `fp8_boot_ok` era demasiado amplio: contaba las rutas HTTP "(disabled)" y habría dado 0 aunque todo funcionase. Ahora solo cuenta avisos sobre LoRA, caché de prefijo o fp8.
- Coste del intento: ~2 arranques y ~8 min de L4 (panel pendiente). El reintento (`b9_phase3c2_fp8`, solo fp8, peor caso $0,37) reutiliza el brazo bf16 y **necesita OK**.

### Fase 3c · G3-FP8 (2026-12-20, `artifacts/probe_128k_fp8.json`; brazo bf16 de `probe_128k_fp8_try1.json`)

- **G3-FP8: fallado** (`kv_bf16_only`). Lo que falla:
  - **Exactitud, falla de verdad:** Δ fp8 − bf16 en los 400 ítems cortos = **−1,0 puntos** (70,75 % frente a 71,75 %), IC95 inferior **−3,49**, por debajo del límite de −1,5. Con n = 400, el umbral solo se cumple si casi no hay discordancias. El efecto puntual es pequeño, pero el gate no lo puede descartar. El veredicto no se toca.
  - **`fp8_boot_ok` = 0, falso positivo de mi detector:** casó con la línea de volcado de configuración del motor (contiene `kv_cache_dtype='fp8'` y `'disable'` en otra opción). No hubo ningún aviso real de LoRA, caché de prefijo o fp8 desactivados: `prefix_caching_active.fp8` = 1 y `lora_differs.fp8` = 1. Aunque fuese 1, el gate fallaría igual por la exactitud.
- **Pasan:** top-1 50/50 igual que bf16, |Δlogprob| 0,048, caché de prefijo activa (ratio 0,04), LoRA diferenciado.
- **Informado, sin decidir (G3-128K-FP8 queda bloqueado por G3-FP8):**
  - KV 573.692 tokens (1,78 × bf16); arranque 128 s.
  - **ITL p50 a 128k: 31,7 ms (base) / 35,2 ms (LoRA)**, frente a 40,3 / 44,0 en bf16. Confirma que fp8 resuelve la velocidad de escritura.
  - TTFT sin caché a 128k: 41,6 / 45,6 s.
  - Chat a 80k con caché: p95 2,52 s (la 1.ª hermana 2,9 s; las demás 1,0 s).
- **Consecuencias según la cadena preregistrada:** G3-262K queda bloqueado (requiere G3-FP8 y G3-128K). El `on_fail` de G3-FP8 cierra la Fase 5 (1M). Ventana candidata: **64k**.

### Opción a) · diseño (decisión del operador 2026-12-20, ANTES del dato)

- **Variante `fair-b4608`:** presupuesto de 4.608 tokens por paso (8 bloques de 576), trozo 2.304, retención 2.304. Una L4 a 128k (`b9_phase3d_b4608`, peor caso $0,31). Mide las hermanas a 128k y a 32k y los escenarios del planificador (1 ronda).
- **Regla de adopción** (frente a `fair-a2304`):
  - 1.ª hermana a 128k ≤ 3,0 s (era 5,04);
  - chat bajo carga p95 ≤ 3,5 s (era 3,20; +10 %);
  - prefill de 32k en solitario ≤ 6,0 s (era 5,43; +10 %);
  - ITL p50 a 8k ≤ 40 ms;
  - hermanas a 32k p95 ≤ 1 s.
  
  Si las cumple todas, sustituye a `fair-a2304` como configuración candidata.

### Opción a) · resultado (2026-12-20, `artifacts/probe_sib_fair-b4608.json`)

**`fair-b4608` cumple las 5 condiciones y sustituye a `fair-a2304` como configuración candidata.**

| Condición | `fair-a2304` | `fair-b4608` | Límite |
|---|---:|---:|---:|
| 1.ª hermana a 128k | 5,04 s | **2,88 s** | ≤ 3,0 |
| Chat bajo carga p95 | 3,20 s | **1,68 s** | ≤ 3,5 |
| Prefill de 32k en solitario | 5,43 s | 5,37 s | ≤ 6,0 |
| ITL p50 a 8k | 24,3 ms | 24,2 ms | ≤ 40 |
| Hermanas a 32k p95 | 0,98 s | 0,53 s | ≤ 1 |

- Confirma la causa de los 5 s: con la mitad de presupuesto, el hueco entre puntos de control y el tiempo de la 1.ª hermana se reducen a la mitad (2,88 s; las siguientes, 1,11 s).
- Con trozos más pequeños, el chat se cuela antes: 1,68 s frente a 3,20 s. Un prefill largo en solitario no es más lento (5,37 s a 32k). La KV sube a 345.100 tokens: el presupuesto menor reserva menos memoria de activaciones.
- 4 agentes con 16k compartidos: 3 de 4 reutilizan 16.128 tokens (5,7 / 5,7 / 8,4 / 8,5 s). 4 distintos de 24k: 7,2 / 8,6 / 14,6 / 16,0 s. Multi-LoRA: ~35 ms/token por brazo.
- Una sola ronda y sin control del mismo día: la comparación con `fair-a2304` es entre días distintos de la misma imagen y la misma GPU.

### Fase 3e · B: decodificación más rápida en bf16 (decisión del operador 2026-12-20: "B, luego A"; diseño ANTES del dato)

**Preflight gratuito:**
- **Pesos MTP:** el checkpoint del Volume (`/vol/b3_6/models/Qwen3.5-4B`) trae `mtp_num_hidden_layers = 1` y 15 tensores `mtp.*` (función CPU, 0 €).
- **vLLM, MTP:** reconoce `qwen3_5` → `Qwen3_5MTP` (`config/speculative.py`). Con LoRA el borrador no usa el adaptador (`v1/worker/gpu/spec_decode/eagle/utils.py`: *"The drafter does not use the target's LoRA adapter"*). La salida la verifica el modelo con LoRA, pero se aceptarán menos tokens.
- **vLLM, ReplaySSM:** `--use-replayssm` está implementado para Qwen3.5 (`SupportsReplaySSM`). Evita guardar el estado completo de GDN en cada paso de decodificación. Según `config/cache.py`, GDN solo lo admite en la decodificación estándar con Triton, así que se prueba aparte de MTP.

**Medición (`b9_phase3e_dec`, 4 L4 en paralelo):**
- Brazos: `dec-ctl` (`fair-b4608`), `dec-mtp1`, `dec-mtp2` y `dec-replay`.
- El ITL se mide **por token**: con MTP un trozo SSE trae varios tokens.

**Gate nuevo G3-128K-DEC** (G3-128K sigue fallado):
- ITL a 128k (base): p50 ≤ 40 ms y p95 ≤ 100 ms.
- ITL p50 a 128k con LoRA ≤ 50 ms.
- TTFT sin caché a 128k ≤ 60 s.
- Frente al control: top-1 ≥ 97 % y salidas voraces idénticas en ≥ 90 % de 20 prompts.
- Se elige el brazo con menor ITL a 128k entre los que pasan todo.
- **Si pasa:** junto con lo medido en 3b (arranque, snapshot, KV, chat a 80k), 128k bf16 pasa a ser candidata y se abre un gate propio para 262k bf16.

Peor caso $1,23 (sin margen dentro de los $3,86; queda dentro del crédito mensual).

### Fase 3e · resultados (2026-12-20, `artifacts/probe_dec_128k.json`)

| Brazo | KV | ITL p50 / p95 128k base | ITL p50 128k LoRA | TTFT 128k base | ITL p50 8k | Voraces idénticas | top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dec-ctl | 345.100 | 40,3 / 40,9 ms | 44,0 | 38,5 s | 24,4 | — | — |
| dec-mtp1 | 286.720 | 43,0 / 86,3 | 44,7 | 41,8 | 16,6 | 7/20 | 50/50 |
| **dec-mtp2** | 271.853 | **32,0 / 95,0** | **32,9** | 41,4 | 13,2 | 7/20 | 50/50 |
| dec-replay | 345.100 | 40,1 / 40,6 | 43,8 | 38,7 | 24,2 | 4/20 | 50/50 |

- **G3-128K-DEC: fallado** (`max_window_64k`). Ningún brazo pasa todo. El mejor, `dec-mtp2`, cumple todos los checks de latencia y top-1, pero solo 7 de 20 salidas voraces son idénticas al control (≥ 18 exigidas). El veredicto no se toca.
- **Lectura del check que falla:** `dec-replay` no cambia la decodificación de forma significativa (ITL igual) y aun así solo coinciden 4 de 20. En bf16, cualquier cambio de kernel o de forma de lote hace divergir una salida voraz larga en algún token sin que la calidad cambie necesariamente. Por eso "salida idéntica" mide ruido numérico además de pérdida real. El diseño correcto habría sido medir exactitud pareada, igual que G3-FP8. Es un error de diseño mío, documentado, que no cambia el veredicto.
- **MTP 2:** acepta 5.075 de 7.248 tokens propuestos (70 %), ~2,4 tokens por paso. ITL ×0,54 a 8k y ×0,79 a 128k. Con LoRA rinde igual que con base a 128k (32,9 ms). Coste: la KV baja a 271.853 (sigue por encima de 262.144) y el p95 del ITL sube a 95 ms por los pasos con rechazo.
- **MTP 1:** a 128k es más lento que el control (43 ms): la verificación no compensa con un solo token. **ReplaySSM:** sin mejora medible.

### Fase 3f · exactitud de fp8 y MTP 2, y MTP bajo carga (decisión del operador 2026-12-20; diseño ANTES del dato)

- **Decisiones del operador:**
  - La pérdida de exactitud aceptable es de **1,5 puntos** (límite inferior del IC95 ≥ −1,5).
  - Se lanza la evaluación conjunta.
  - Aviso del operador: con MTP la máquina hace unas ×2 de trabajo por usuario, así que los SLO bajo concurrencia pueden empeorar y hay que medirlos.
- **Medición:** 800 ítems MC nuevos, disjuntos de los 400 de 3c. Tres brazos a 128k:
  - `dec-ctl` (bf16, `fair-b4608`): la referencia.
  - `fp8-b4352`: fp8 con el troceo de la opción a) en bloques de 1.088. Mide también latencia a 128k y chat a 80k.
  - `dec-mtp2`: mide también decodificación con 1, 4 y 8 usuarios simultáneos a 8k, igual que el control.
- **Gates nuevos:**
  - **G3-FP8-ACC:** IC inferior ≥ −1,5 en los 800 ítems, más los umbrales de G3-128K-FP8 y KV ≥ 262.144.
  - **G3-MTP-ACC:** IC inferior ≥ −1,5.
  - **G3-MTP-LOAD:** con 8 usuarios, ITL por usuario p50 ≤ 40 / p95 ≤ 100 ms y rendimiento agregado ≥ 90 % del control.
  - G3-FP8 y G3-128K-DEC siguen fallados.
- **Potencia (supuesto):** con n = 800 el error estándar de Δ ronda 0,9 puntos. Si la pérdida real es de ~1 punto, G3-FP8-ACC fallará casi seguro. Solo pasa si la pérdida real es ≈ 0.

### Fase 3f · resultados (2026-12-20, `artifacts/probe_acc_new800.json`)

**Exactitud, 800 ítems nuevos frente a bf16 del mismo lanzamiento (53,75 %):**

| | Exactitud | Δ | IC95 inferior | Límite |
|---|---:|---:|---:|---:|
| fp8 | 54,00 % | +0,58 | **−0,75** ✅ | ≥ −1,5 |
| MTP 2 | 52,75 % | −0,92 | **−2,42** ❌ | ≥ −1,5 |

- **G3-FP8-ACC: fallado** (`max_window_64k`), pero **solo por el chat a 80k con caché: p95 1,90 s** (≤ 1). La exactitud pasa con holgura: la pérdida de −1,0 de 3c no se reproduce, aquí fp8 sale +0,58. Pasan también:
  - KV 624.104 (cabe 262k);
  - TTFT sin caché a 128k: 41,6 / 46,0 s;
  - ITL a 128k: 31,7 / 31,9 ms (base) y 35,4 ms (LoRA).
  
  A 80k la 1.ª hermana tarda 2,13 s y las demás 0,99-1,00 s, frente a 0,75 s en bf16. Con KV fp8 el prefill del sufijo sobre un contexto largo es más lento, y el acierto estable queda justo en el límite.
- **G3-MTP-ACC: fallado** (`mtp_rejected`): IC inferior −2,42. En teoría MTP no cambia la distribución con T = 0 (el modelo verifica), pero no se puede descartar una pérdida mayor de 1,5 puntos con n = 800. **G3-MTP-LOAD queda bloqueado.**
- **MTP bajo carga (informado, sin veredicto):** la preocupación del operador **no se confirma** hasta 8 usuarios a 8k.

  | Usuarios | ITL p50 / p95 control | Tokens/s agregados control | ITL p50 / p95 MTP 2 | Tokens/s agregados MTP 2 |
  |---|---|---:|---|---:|
  | 1 | 24,4 / 25,2 | 41 | 13,1 / 39,0 | 51 |
  | 4 | 29,1 / 29,8 | 103 | 15,9 / 47,5 | 125 |
  | 8 | 34,9 / 35,9 | 127 | 20,0 / 75,9 | 142 (×1,12) |

  La decodificación de la L4 está limitada por memoria, no por cómputo: verificar 3 tokens cuesta casi lo mismo que generar 1. A más usuarios la ventaja se reduce (×1,24 → ×1,12) y el p95 sube.
- **Estado de la ventana:** 64k candidata. Para 128k: bf16 falla solo el ITL (40,3); fp8 falla solo el chat a 80k (1,90 s); MTP 2 arregla el ITL pero falla la exactitud.

### Fase 3g · backend de atención con KV fp8 (auditoría y diseño, ANTES del dato)

- **Auditoría** (agente Opus, solo lectura, `D:\qwen\s0\vllm_fp8_audit\REPORT.md`; citas comprobadas):
  - No es un bloqueo arbitrario. FA2 no implementa las escalas de descuantización (`vllm_flash_attn/flash_attn_interface.py`, *"Not supported by FA2"*). `fa_utils.py:213-237` solo admite KV fp8 con FA3 (sm90) o FA4 (sm100).
  - FA3 usa instrucciones solo de Hopper (wgmma/TMA): conocimiento público, no verificable sin las `.so`.
  - Ada sí tiene MMA fp8: lo que falta es un kernel. En sm_89 con KV fp8 vLLM cae a **FlashInfer**, que convierte fp8→bf16 dentro del kernel y hace MMA bf16. El prefill no gana cómputo y paga la conversión; la decodificación gana ancho de banda.
  - vLLM ya trae un kernel Triton que descuantiza solo las páginas del prefill (`trtllm_prefill_attn_kvfp8_dequant`), pero solo lo usa en SM100.
- **Decisión del operador (2026-12-20):** probar las dos opciones: el flag `--attention-backend TRITON_ATTN` y un parche propio (fork y PR). Para el prefill en sm_89 con KV fp8, el parche descuantiza a bf16 solo las páginas del prefill y usa FA2 bf16; la decodificación sigue en FlashInfer fp8. Se activa con `VLLM_SM89_FP8KV_PREFILL_FA2=1`. El fichero parcheado se versiona en `b3_9_long_context/patches/` y se superpone en la imagen. Si el test unitario de GPU (frente a una referencia en PyTorch) falla, el brazo no sirve tráfico.
- **Medición (`b9_phase3g_be`):** tres L4 a 128k con `fp8-b4352`: `fp8-fi` (FlashInfer por defecto, control), `fp8-triton` y `fp8-patch`. Se registran las líneas de backend del log. Paridad de 50 prompts frente a `fp8-fi`, chat con caché a 80k y latencia a 128k (base y LoRA).
- **Gate nuevo G3-128K-FP8-BE:**
  - TTFT p95 con caché a 80k ≤ 1 s;
  - ITL a 128k: p50 ≤ 40 y p95 ≤ 100 ms;
  - TTFT sin caché a 128k ≤ 60 s;
  - KV ≥ 262.144;
  - frente a `fp8-fi`: top-1 ≥ 97 % y |Δlogprob| ≤ 0,10. La exactitud se hereda de G3-FP8-ACC (IC −0,75).
  - Elige el brazo con menor TTFT a 80k entre los que pasan todo.

### Fase 3g · resultados (2026-12-20, `artifacts/probe_fp8_backend.json`)

- **G3-128K-FP8-BE: ningún brazo pasa** (`choose_be` = None). Sin veredicto favorable; ventana candidata **64k**.
- **Backend real confirmado en el log:** *"FlashInfer resolved query dtypes: prefill=torch.bfloat16 … kv_cache_dtype=torch.float8_e4m3fn, arch=sm89"*.
- **`fp8-fi` (control):** chat a 80k con caché p95 2,02 s (1.ª hermana 2,26 s; aciertos 1,06 s). TTFT a 128k 42,1 s. ITL 31,7 ms. KV 624.104. Reproduce 3f.
- **`fp8-triton`:** peor. Aciertos a 80k 1,46 s, TTFT a 128k 58,1 / 62,0 s (LoRA por encima de 60). ITL igual (31,6 ms). Numérica igual a FlashInfer (top-1 50/50, |Δ| 0,038). KV 669.475. Descartado.
- **`fp8-patch`: no sirvió tráfico.** Su test unitario en la L4 falló la tolerancia: max |Δ| = 0,03125 en todos los casos, con límite de 0,02.
  - El valor es idéntico en los 6 casos (páginas de 16 / 64 / 1.088, NHD / HND). Encaja con un ulp de bf16 en la salida (FA2 pasa P a bf16 antes de P·V) y no con un error de indexado, que daría diferencias grandes y variables. Es una **hipótesis sin verificar**: el test no midió el error de FlashInfer fp8 ni de FA2 bf16 frente a la misma referencia fp32, así que no hay con qué comparar. Por la regla preregistrada, el brazo no se sirvió.
  - **Tiempos del kernel por capa** (78k de contexto + 2k nuevos): camino nuevo **47,7 ms**, FlashInfer fp8 59,7 ms y FA2 sobre caché bf16 50,9 ms. El parche ahorra ~12 ms por capa, unos 96 ms en las 8 capas de atención (supuesto lineal).
- **Lectura importante:** la diferencia real entre fp8 y bf16 en un acierto a 80k es ~0,3 s (1,06 frente a 0,75 s). La parte de kernels de atención que explica la medida es de solo ~70-100 ms (8 × 9-12 ms). **La mayor parte de la diferencia no está en el kernel de atención.** Con el parche, el acierto quedaría en torno a 0,95 s (supuesto), justo por debajo de 1 s, y la 1.ª hermana (2,26 s) sigue siendo el problema principal del p95. Hace falta perfilar (torch profiler o nsys) una petición con acierto a 80k en fp8 frente a bf16 antes de seguir parcheando.

### Comparación fp8 frente a bf16 a 80k: medida contaminada (detectada el 2026-12-20)

- El agente de causa raíz (`patches/rootcause/REPORT.md`) predijo ~1,8 s para los aciertos bf16 a 80k y nosotros medimos 0,75 s. Al revisarlo: en 3b (bf16) la petición que puebla la caché a 80k tardó **2,07 s**. En fp8 (3f, 3g) tardó 18,8-19,8 s. `Runner.prefix` usa la misma semilla (888001) para el prefijo a 128k y a 80k, y en 3b la prueba de 128k iba antes. Así que el prefijo de 80k ya estaba en caché y la petición que lo poblaba actuó como **hermana** del prefijo de 128k: registró una unión de prefijos exactamente en P.
- **Consecuencias:**
  1. Los 0,75 s de bf16 y los ~1,0-1,06 s de fp8 **no son comparables**: los historiales de caché son distintos.
  2. El check `ttft_p95_s.prefix_hit.80k.base` de G3-128K (0,756 s, aprobado) se midió con esa ventaja. El veredicto de G3-128K no cambia (ya está fallado por el ITL), pero ese 0,756 no debe usarse como referencia de bf16.
  3. Hace falta un A/B limpio: mismo orden, caché vacía y semillas propias en los dos brazos.
- **Desglose del agente para las hermanas 2-5, estimado sin medir:**
  - con fp8 se recalculan 2.480 tokens y con bf16 2.544, así que la granularidad de 1.088 no es la causa;
  - la atención explica 70-100 ms;
  - el resto no se explica leyendo Python. Hay que perfilar.
- **Sus propuestas:**
  1. `--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint`: la unión queda exacta y solo se recalculan los 2.048 nuevos (estima −185 ms).
  2. Un parche de puntos de control de GDN cada intervalo, también cuando la petición va sola (`patches/rootcause/mamba_checkpoint_interval.diff`).
  3. El parche de prefill fp8 (−96 ms).

### Fase 3h · A/B limpio a 80k + perfil (diseño, ANTES del dato)

- Brazos (4 L4 a 128k, caché vacía, semillas propias 990001/995001): `bf16` (fair-b4608), `fp8` (fp8-b4352), `fp8-pmu` (+ `--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint`), `fp8-pmu-patch` (+ parche v2, `--gpu-memory-utilization 0.87`; solo sirve si `patches/v2/test_sm89_fp8_prefill.py` da ALL OK en la L4).
- Medidas: 5 hermanas a 80k (1.ª y resto, `cached_tokens`), paridad, latencia a 128k. En `bf16` y `fp8`, perfil de torch (`--profiler-config`) de un acierto a 80k con tablas `profiler_out`.
- Gate G3-FP8-80K (arriba en gates.json).

### Fase 3h · resultados (2026-12-20, `artifacts/probe_ab_80k.json`)

- **G3-FP8-80K: FAIL.**
  - Mejor brazo: `fp8-pmu-patch`.
  - p95 de las hermanas: 1,61 s (límite 1 s). La 1.ª hermana tarda 1,81 s (límite 1,5 s).
  - Todo lo demás pasa: ITL 31,7 ms; TTFT a 128k de 35,7 s en base y 39,6 s con LoRA; KV 583.774; top-1 0,98; |Δ| 0,043.
  - Con 5 hermanas, el p95 lo marca siempre la 1.ª. Ni bf16 lo pasaría (1,68 s).
- **A/B limpio a 80k** (1.ª hermana / mediana de las demás):

  | Brazo | 1.ª hermana | Mediana resto |
  |---|---|---|
  | bf16 | 1,89 s | 0,83 s |
  | fp8 | 2,14 s | 0,95 s |
  | fp8-pmu | 2,11 s | 0,94 s |
  | **fp8-pmu-patch** | **1,81 s** | **0,81 s** |

  **fp8 con el parche v2 es más rápido que bf16** en las hermanas, en el TTFT a 128k (35,7 frente a 37,8 s) y en ITL (31,7 frente a 40,2 ms), con 1,7 veces su KV. El test del parche v2 en la L4 da ALL OK: su error frente a la referencia fp32 está a la par con FlashInfer fp8 y con FA2 bf16 (cos ≥ 0,99999). A 80k el kernel tarda 49,9 ms, frente a 62,0 ms de FlashInfer y 53,8 ms de FA2 bf16.
- **La contaminación de 3b queda confirmada:** con la caché limpia, bf16 da 0,83 s y no 0,75 s, y su 1.ª hermana tarda 1,89 s.
- **`--prefix-match-unit 64` no tuvo efecto:** `cached_tokens` sigue en 77.248, igual que sin el flag. Está por averiguar si el flag no se aplica en el camino híbrido o si el acierto se alinea igualmente al bloque. La propuesta 1 del agente queda refutada tal como estaba planteada.
- **Perfil de un acierto a 80k** (torch profiler, un paso de 2,5k tokens):

  | | bf16 | fp8 |
  |---|---|---|
  | Paso total | 823 ms | 907 ms |
  | Atención | 537 ms (FA2 splitkv, 67 ms/capa) | 635 ms (FlashInfer, 79 ms/capa) |
  | GEMM fp8 | 174 ms | 161 ms |
  | GDN | ~65 ms | ~62 ms |

  **La atención es el ~65-70 % del acierto.** La diferencia entre fp8 y bf16 sí está en la atención, no fuera de ella como yo había supuesto en 3g: allí comparaba contra la medida contaminada.
- **Siguiente:**
  1. La **1.ª hermana** (+1 s sobre el resto) es el parche de puntos de control de GDN por intervalo (`patches/rootcause/mamba_checkpoint_interval.diff`).
  2. Para bajar del umbral con margen, el kernel de atención de prefill sobre un contexto largo: 2,5k q × 80k kv × 8 capas ≈ 400 ms con el parche.

### Fase 3i · puntos de control GDN + kernel Triton (diseño, ANTES del dato)

- Brazos sobre fp8 + parche v2 (`--gpu-memory-utilization 0.87`): A control; B `VLLM_GDN_CKPT_INTERVAL=-1`; C `=1088` + retención 1088; D = B + `VLLM_SM89_FP8KV_PREFILL_TRITON=1` (antes, test GPU con `SWEEP=1` y volcado de registros/smem/spills por configuración, al estilo de la reducción de presión de registros del fork llama.cpp en Pascal; si el test falla, D no sirve).
- Gate G3-FP8-80K-3I (gates.json). Esperado por los agentes (supuestos): 1.ª hermana ~1,3-1,5 s (B) / ~0,9 s (C); Triton −6 a −12 ms/capa a 80k.

### Fase 3i · resultados (2026-12-20, `artifacts/probe_3i.json`)

- **G3-FP8-80K-3I: FAIL.**
  - El mejor brazo por p95 es C: p95 0,94 s y 1.ª hermana 0,94 s, así que pasa los dos SLO de 80k.
  - Falla solo el coste en frío: +1,76 s a 128k frente a A, con límite de +1 s.
  - Todo lo demás pasa: paridad idéntica (top-1 1,0, |Δ| 0), ITL 31,8 ms, TTFT 38,0 / 41,5 s y KV 583.774.
- **Hermanas a 80k** (1.ª hermana / mediana del resto; `cached_tokens` de la 1.ª):

  | Brazo | 1.ª hermana | Mediana resto | `cached_tokens` 1.ª |
  |---|---|---|---|
  | A | 1,84 s | 0,82 s | 73.984 |
  | B (`-1`) | 1,18 s | 0,83 s | 76.160 |
  | C (1088) | 0,94 s | 0,93 s | 77.248 |
  | D | 1,88 s | 1,31 s | — |

  Los `cached_tokens` coinciden exactamente con la predicción del agente.
  - **B** apenas cuesta en frío (+0,11 s) y deja la 1.ª hermana en 1,18 s.
  - **C** iguala todas las hermanas, pero el resto empeora ~0,1 s: el propio sufijo de 2.480 se trocea en 3 pasos de 1.088.
- **D: el kernel Triton es más lento.** El TTFT en frío a 128k sube +22 s y los aciertos pasan a 1,31 s. El volcado de ocupación muestra la causa: **255 registros por hilo y 120-142 spills** en todas las variantes (smem 56-72 KB, 4 warps, 2 etapas). Es el mismo problema de presión de registros que resolvió el fork de llama.cpp en Pascal (14bb12d). Con head_dim 256 y 4 cabezas Q empaquetadas, el acumulador `[64×256]` en fp32 no cabe en registros. El test de exactitud pasa (ALL OK).
- **Siguiente (propuesta):**
  1. Combinar B y C: puntos de control cada 1.088 sin trocear el último tramo de un prefill que ya cabe en el presupuesto. Así la hermana va en un paso y la que puebla deja estados finos. La ganancia esperada se acerca a C sin su +0,1 s. El coste en frío habría que reducirlo con un intervalo intermedio (p. ej. 1.088 solo en los últimos N tokens no es posible sin conocer P, así que habría que estudiarlo).
  2. Triton: dividir head_dim en dos mitades de 128 para el acumulador (o BLOCK_M 32 / 8 warps) para bajar de 255 registros y eliminar los spills, como en 14bb12d.

### Fase 4 · prueba final a 262k (diseño, ANTES del dato; OK del operador 2026-12-20)

- El operador acepta un SLO que crece con la longitud y pide cerrar. La configuración queda congelada en fp8-b4352 + parche v2 + `VLLM_GDN_CKPT_INTERVAL=-1` (retención 2176), con `--max-model-len 262144`.
- 2 L4 (base / LoRA). Escenario principal: un chat o agente que crece. Se carga ~L−10k y se hacen 5 turnos, cada uno con +2.048 tokens sobre el prompt anterior, a 80k, 128k y 262k. Secundario (solo base): una rama nueva sobre un prefijo ya cargado (hermanas). Latencia sin caché a 262k (base / LoRA) e ITL.
- Gate G4-262K (gates.json). Turno ≤ 0,4 + 0,6·L/100k s. Lo que le dije al operador (≈ 0,3 + 0,6·L/100k, "~0,8 s a 80k") quedaba por debajo de lo ya medido a 80k (0,83 s); ajusté la constante a 0,4 y se lo comuniqué.
- Los kernels Triton y los puntos de control v2 pasan a mejoras posteriores, no a requisitos.

### Fase 4 · resultados (2026-12-20, `artifacts/probe_final_262k.json`)

- **G4-262K: FAIL**, solo por LoRA y por poco:
  - turno a 128k: 1,216 s frente a 1,19 (−29 ms);
  - turno a 262k: 2,022 s frente a 1,97 (−49 ms).
  - Los demás checks pasan.
- **Base pasa todo:**

  | Métrica | 80k | 128k | 262k |
  |---|---|---|---|
  | Turnos | 0,69 s | 1,13 s | 1,93 s |
  | 1.ª hermana | 1,17 s | 1,23 s | 2,50 s |

  - Carga sin caché a 262k: 112 s (LoRA 122 s).
  - ITL a 262k: 40,0 ms (LoRA 44,0 ms).
  - KV: 607.125 tokens.
- **LoRA cuesta un 5-13 % más por turno** (0,78 / 1,22 / 2,02 s). El SLO escalado se fijó sin margen para LoRA. Por la regla de no editar gates después del dato, el veredicto se queda en FAIL. La decisión es del operador.
- Los `cached_tokens` de los turnos aciertan siempre en el prompt anterior completo, alineado al bloque (p. ej. 259.776 a 262k): el patrón de agente funciona como se esperaba.

### Decisión del operador sobre G4-262K (2026-12-20)

- El veredicto registrado no cambia: FAIL por LoRA (−29 / −49 ms). El operador acepta la ventana de 262k tal cual y trata el SLO de LoRA como base + ~10 %.
- Despliegue preparado en `topology-moe-gateway` (rama `feat/context-window-single-source`, commits 512aac1 y siguientes), sin desplegar:
  - ventana 262.144;
  - flags y parches de la configuración congelada (sha256 en `serving/patches/MANIFEST.json`);
  - TTFB del gateway escalado con el prompt (65 s + 0,6 ms/token), porque la carga sin caché a 262k (112-122 s) superaba los 65 s fijos y habría hecho failover.
- Abierto: calidad de los LoRA en contexto largo (punto 4 del plan, sin medir).

## Fase 4b — calidad de los LoRA en contexto largo (G4-LORA-LONG, 2026-12-21)

20 agujas (códigos de 7 dígitos) por pajar, configuración congelada de la Fase 4, un L4, 756 s de reloj. Artefacto: `artifacts/probe_lora_long.json`.

| L | base | finanzas | ciencia |
|---|---|---|---|
| 8k | 1,00 | 1,00 | 1,00 |
| 32k | 1,00 | 1,00 | 1,00 |
| 128k | 1,00 | 1,00 | 1,00 |
| 262k | 0,90 | 0,75 | 0,80 |

- Veredicto: **FAIL** por `niah_margin.262k.fin = -0,05` (finanzas: 3 agujas menos que el base). Ciencia pasa justo en el límite (0,00).
- Todos los fallos a 262k, también los del base, son códigos equivocados, no negativas a responder.
- Regla preregistrada (on_fail): `lora_finanzas_sft` va al base por encima de 128k; `lora_ciencia` sirve la ventana completa.
- **Decisión del operador (2026-12-21):** se sigue sirviendo `lora_finanzas_sft` en toda la ventana, sin enrutado por longitud. Se asume la degradación a 262k (0,75 frente a 0,90 del base) a cambio del beneficio en su dominio. El veredicto de G4-LORA-LONG sigue en FAIL. **Experimento y optimización de B3.9 cerrados.**
