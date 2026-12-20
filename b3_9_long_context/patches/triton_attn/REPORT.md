# Prefill de contexto largo en sm_89 con KV fp8: kernel Triton paginado (Qwen3.5-4B, L4)

Ficheros de esta carpeta:
- `flashinfer.py`: es el v2 más la ruta Triton.
- `flashinfer.diff`: diff contra `vllm/v1/attention/backends/flashinfer.py` original (6 hunks).
- `test_sm89_fp8_triton_prefill.py`: test de GPU.

`py_compile` pasa en los dos `.py`. **No se ha ejecutado en GPU**: en local no hay sm_89 ni Triton. Los supuestos van marcados con **[S]**.

## 0. Números de referencia, corregidos

Atención causal con desplazamiento de contexto. La consulta i ve `ctx+i+1` claves, así que hay que usar la media `ctx + q/2`, no 80k.

FLOPs por capa = 4·q·(ctx+q/2)·d·Hq.

| caso | FLOP/capa | ideal bf16 a 121 TF | ideal con QK fp8 (½ en fp8) | ideal con todo fp8 |
|---|---|---|---|---|
| 77 520 + 2 480 (80k) | 3,20 T | 26,4 ms | 19,8 ms | 13,2 ms |
| 128k − 2 480 + 2 480 | 5,27 T | 43,6 ms | 32,7 ms | 21,8 ms |

- El 3,25 T de la petición está bien redondeado; el valor exacto es 3,20 T.
- "MMA fp8 ≈ 13,5 ms" solo vale si **también** P·V va en fp8. Con QK en fp8 y PV en bf16, el ideal es ~20 ms.
- **[S]** Los 121 TF bf16 densos requieren acumulación fp32 a tasa completa (la L4 es una tarjeta "pro", así que es probable) y el reloj de boost. Con el límite de 72 W, la L4 sostiene ~1,6–1,8 GHz. Una cota realista es ~95–105 TF, es decir ~31–34 ms/capa a 80k.
- Las exponenciales (3,2·10⁹ por capa) cuestan ~1,7 ms en las SFU y no limitan.
- Los tiempos medidos equivalen a: FA2 paginado 67 ms = 48 TF (40 % del pico); v2 50 ms = 64 TF (53 %).

## 1. Por qué FA2 se queda en ~40–53 %

- **`splitkv` no significa que haya split.**
  - En FA2, cuando hay `block_table` (KV paginado), `flash_api.cpp` llama a `run_mha_fwd(..., force_split_kernel=paged_KV)` **[S: código upstream de flash-attention, no está en el árbol local]**. El kernel es el `flash_fwd_splitkv_kernel` aunque `num_splits=1`.
  - vLLM pasa `num_splits=0` (`vllm/vllm_flash_attn/flash_attn_interface.py:202`, y el valor llega en `:400`), con lo que decide la heurística. Con 39 bloques M × 16 cabezas = 620 CTAs (más de 10 por SM) elige 1 split. No hay coste de combinación.
  - El v2 (ragged, sin paginar) ya usa el kernel sin split. Por eso la ganancia de v2 (67 → 50 ms) no viene del split.
- **head_dim 256 en sm_8x** **[S: upstream `run_mha_fwd_hdim256` / splitkv traits]**:
  - Las tiles son de 64×64 con 4 warps. La smem es Q 32 KB + K 32 KB + V 32 KB ≈ 96 KB de los 99 KB, lo que deja **1 CTA = 4 warps por SM**.
  - Eso es un warp por sub-partición: sin ocultación de latencia, y el `cp.async` de K/V no se solapa bien con la MMA.
- **GQA no aprovechado.** Cada CTA atiende una sola cabeza Q. Cada K/V bf16 se relee 4 veces (una por cabeza del grupo), con una intensidad de ≈64 FLOP/B frente a L2. Al pico harían falta ~1,9 TB/s de L2, cerca o por encima de lo que da Ada **[S]**.
- **FlashInfer fp8 (79 ms):** usa la misma limitación de tile para d=256 y además convierte fp8→bf16 dentro del bucle sin empaquetar GQA en M **[S]**.

## 2. Kernel propuesto: `_sm89_fp8kv_paged_prefill_kernel` (`flashinfer.py:603`)

- **Lectura directa del caché fp8 paginado.** Va por `block_table` con gather por token (`tok // PAGE`, `:681`). Sirve con cualquier página (16, 64, 1088, o una que no sea múltiplo de BLOCK_N) y con cualquier layout (strides reales).
- **Sin buffer bf16:** se eliminan los 335 MB (80k) / 540 MB (128k) temporales de v2 y su paso de descuantización.
- **GQA empaquetado** (`:643-646`):
  - Las filas M son `BLOCK_T tokens × G=4 cabezas`, y cada tile K/V cargada alimenta 4 cabezas.
  - La intensidad sube a ~128 FLOP/B (K/V en fp8 con M=64) y a ~256 FLOP/B con M=128.
- **Causal con desplazamiento:** `pos = ctx + t` (`:662`).
  - Los bloques totalmente visibles no llevan máscara (`kv_full`, `:668`). Solo se enmascaran los 1–2 últimos bloques de la diagonal (`:695`).
  - Las tiles más pesadas se lanzan primero (`:635`).
- **Precisión:**
  - Por defecto, QK en bf16: K e4m3→bf16 es exacto y `k_scale` se pliega en la escala.
  - P se redondea a bf16, V e4m3→bf16 es exacto y `v_scale` se aplica una vez al final (`:704-708`).
  - Es la misma cadena de redondeos que FlashInfer, sin el redondeo extra de V que tenía v2.
- **Variante `fp8qk`** (`:653-658`): Q se cuantiza por (token, cabeza) con escala amax/448 y el `tl.dot` es e4m3×e4m3 (mma.sync e4m3 en sm_89, Triton ≥3 **[S]**).
- **P·V en fp8 descartado a priori.** P en [0,1] con 3 bits de mantisa da un error relativo de 2⁻⁴ por peso, peor que FI. Además, el ahorro ideal es solo 20 → 13 ms.
- **Configuración por defecto:** BLOCK_N=64, M=64 (block_t=16), 4 warps, 2 stages.
  - Cálculo de smem: Q bf16 32 KB + 2×(K+V fp8 32 KB) ≈ 96 KB → cabe.
  - ~128 registros de acumulador por hilo.
  - Se ajusta con `VLLM_SM89_FP8KV_TRITON_CFG="block_t,warps,stages"`. `SWEEP=1` en el test mide 6 configuraciones.

## 3. Integración (opt-in)

- **Variable de entorno nueva:** `VLLM_SM89_FP8KV_PREFILL_TRITON=1` (QK en bf16) o `=fp8qk` (`flashinfer.py:594`).
- **Metadatos:** reutiliza los del v2. La activación está en `:2133` (vale con cualquiera de las dos variables).
- **Despacho** en `forward` (`:3262-3283`): cae a dequant+FA2 si el caché no es e4m3, si Q no es bf16 o si d ∉ {64, 128, 256}. Decode no cambia.

## 4. Criterio (fijado antes de medir) y test

- **`tri` y `new` (v2):** el mismo criterio del v2 frente a FI fp8:
  - rel_L2 ≤ 1,25·FI + 1e-4;
  - media|Δ| ≤ 1,25·FI + 1e-5;
  - max ≤ FI + 2 ulp;
  - cos ≥ FI − 1e-5;
  - sanity: rel_L2 < 1e-2, cos > 0,9999.
  - Justificación: `tri` tiene los mismos redondeos que FI y solo cambia el orden de acumulación.
- **`tri8`:** rel_L2 ≤ max(4·FI, 2e-2), mean_rel < 3e-2, cos > 0,999.
  - Estimación previa: con un error de Q de 2⁻⁴/√3 ≈ 3,6 % por elemento, el error en los logits es ~0,03, y los pesos y la salida tienen un error relativo de ~1e-2.
  - **Espero que falle el criterio estricto.** Por eso la variante se marca como REJECTED y solo cuenta para el exit code con `STRICT_FP8QK=1`. La variante recomendada es bf16-QK / bf16-PV con V leída en fp8.
- **Casos:** los del v2 (páginas 16/64/1088, NHD/HND), más 80k (77 520 + 2 480) y 128k con páginas 64 y 1088, con tiempos de tri, tri8, new, fi y fa2.
- Imprime `ALL OK` / `SOME FAILED` y el exit code correspondiente.

## 5. Ganancia estimada [S, sin medir]

- **`tri` en bf16:** objetivo del 60–70 % del pico, es decir **~38–44 ms/capa a 80k** frente a 50 del v2.
  - Son −50 a −100 ms por paso (8 capas), con lo que el paso pasa de ~0,8 a ~0,7–0,75 s.
  - A 128k: ~62–72 ms/capa frente a ~82 estimados para v2, unos −80 a −160 ms por paso.
  - Libera ~0,5 GB de picos de memoria no perfilados.
- **`tri8`, si pasara el criterio:** −15 a −20 % adicional en atención.
- **Riesgos:**
  - Presión de registros o spills con M=128. Hay que usar el sweep.
  - El `if` dentro del bucle puede impedir el pipelining. Alternativa: dos bucles (sin máscara y diagonal).
  - Triton podría convertir fp8→bf16 pasando por f16. Alternativa: hacer QK en fp16 (Q bf16→fp16, con riesgo de rango).
