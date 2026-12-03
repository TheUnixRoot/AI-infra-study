# Programa de Investigación Autónoma (`research_chatroom` · GEMV `PQ2_0 + Q8_1 + __dp4a` sobre `sm_61`)

> **SOLO EDITABLE POR HUMANOS.** El Worker y el Auditor leen este archivo como contrato inmutable de la sesión.

## 1. Objetivo y métrica única

- **Objetivo:** superar al kernel campeón `mul_mat_vec_pq2_0_ordered` de `ArtyomITA/bonsai2-ternary-pascal` (nuestro baseline actual, ~440 GFLOP/s medios) sobre las dimensiones exactas de **Ternary-Bonsai-2-4B (`PQ2_0`)** en **GTX 1050 (`sm_61`)**.
- **Archivo objetivo (`--target-file`):** `b1_2_cuda_gemm/pq2_gemv_kernel.cu`
- **Firma obligatoria (no cambiar):**
  `extern "C" void launch_pq2_gemv_q8(const void * vx, const void * vy, float * dst, int M, int K, cudaStream_t stream);`
- **Semántica exacta (compatible 1:1 con `llama.cpp` / `bin-prism-pascal`):**
  - `vx`: `[M, K / 128]` `block_pq2_0` (34 bytes/bloque: `half d` seguido de `uint8_t qs[32]`). Cada `c ∈ {0,1,2,3}` es un chunk de 32 elementos en `qs + c*8` (`w0` = elems `0..15`, `w1` = elems `16..31`, bits `2*k..2*k+1`).
  - `vy`: formato `GGML_CUDA_Q8_1_PQ2` para 1 columna: primero `K` bytes `int8_t` (permutados por grupos de 16 para emparejar con `(word >> 2k) & 0x03030303u`), y después en `vy + K` el array de `(K / 32)` `half2` con `(d8, int16_t qs_sum)` donde `qs_sum = __half_as_short(__high2half(ds))`.
  - Producto por bloque: `sum(d2 * d8 * (sumi - qs_sum))`, donde `sumi` usa `__dp4a((w >> 2k) & 0x03030303u, a)`.
  - `K` es múltiplo de `128`, `M` puede no ser múltiplo de `16` (se evalúa también `M = 4097`).
- **Métrica física principal:** `GFLOP/s` efectivos medios en las 3 proyecciones de Bonsai-2 4B `(9216x2560)`, `(2560x9216)` y `(2560x4096)` (`higher_is_better: true`).
- **Quality gate obligatorio:** `max_abs_err <= 1e-3` frente a `mul_mat_vec_pq2_0_ordered` en `(9216x2560)`, `(2560x9216)`, `(2560x4096)` y `(4097x2560)`.
- **Umbral mínimo de mejora (`--min-gain-pct`):** `2.5 %`.

## 2. Límites físicos del hardware (GTX 1050 `sm_61`, 2 GB VRAM)

- Arquitectura **Pascal (`sm_61`)**: `5` SMs (`640` CUDA cores), `48 KB` shared memory/SM, ancho de banda DRAM pico `~112 GB/s` (techo real ~80-90 GB/s → ~640-720 GFLOP/s teóricos en `2 bpw`).
- **Dónde está el cuello del baseline (~440 GFLOP/s = ~55 GB/s):**
  1. En `mul_mat_vec_pq2_0_ordered`, cada chunk `c` re-lee `blk->d` **4 veces por bloque de 128** (`c >> 2`) y hace `d2[r] * d8 * sumi` en `float` por chunk, además de cargas de 16 bits (`uint16_t qp[0..3]`) con salto por `w = 0..3`.
  2. `vy` ocupa solo `~2.9 KB` (`K=2560`) a `~10.4 KB` (`K=9216`), cabe entero en `__shared__` memory compartida entre todos los warps del CTA (`int4` / `half2`), o vía `__ldg()`.
  3. Se puede procesar 1 `block_pq2_0` entero por iteración (4 chunks con el mismo `d2[r]`, factorizando `d2[r]` fuera del bucle de los 4 chunks, o cargas `uint2`/`uint4` de `vx`), cambiar `R` filas/warp (`4`, `6`, `8`) y `warps/block` (`2`, `4`, `8`), o reducir con `split-K` en `__shared__` / menos barreras.

## 3. Hipótesis físicas permitidas

1. **Factorizar `blk->d` por bloque de 128 y leer el bloque `qs[32]` más ancho (`uint2` / `uint4` / 32-bit):** leer `d2[r]` una vez por cada 4 chunks (`128` pesos), reducir instrucciones de conversión `__half2float` y acumular `d8 * sumi` o `d2 * ...` reduciendo operaciones FP32 dentro del bucle interno.
2. **Cachear `vy` (`Q8_1_PQ2` + `ds`) en `__shared__` memory por CTA** y aumentar `warps_per_block` (p. ej. `4` u `8` warps/CTA compartiendo `vy` desde shared memory en vez de repetir lecturas L1/L2 por warp).
3. **Ajustar geometría (`R` filas por warp, `warps_per_block`, unroll / software pipelining de cargas `__ldg`):** probar `R=2, 4, 6, 8`, `64/128/256` hilos/CTA, y precarga de `w0, w1` de la siguiente iteración antes del `__dp4a` para ocultar latencia DRAM en Pascal.
4. **Alinear/optimizar accesos a `block_pq2_0` (`34 B`)**: minimizar instrucciones de dirección/extracción (`(w >> 2*k) & 0x03030303u` o `lop3`/shifts) y reducir presión de registros para subir la ocupación en `sm_61`.

## 4. Callejones sin salida prohibidos

- Cambiar la firma de `launch_pq2_gemv_q8`, cambiar el formato de `vx` o `vy`, o ignorar el borde `row0 + r >= M` (se prueba `M = 4097`).
- Relajar `max_abs_err` (> `1e-3`), cachear resultados entre llamadas o especializar ramas para `9216`/`2560`/`4096`.
- Modificar archivos fuera de `b1_2_cuda_gemm/pq2_gemv_kernel.cu`.
