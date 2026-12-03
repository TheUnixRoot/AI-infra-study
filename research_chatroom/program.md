# Programa de Investigación Autónoma (`research_chatroom` · GEMV Ternario `sm_61`)

> **SOLO EDITABLE POR HUMANOS.** El Worker y el Auditor leen este archivo como contrato inmutable de la sesión.

## 1. Objetivo y métrica única

- **Archivo objetivo (`--target-file`):** `b1_2_cuda_gemm/ternary_gemv_kernel.cu`
- **Firma obligatoria (no cambiar):**
  `extern "C" void launch_ternary_gemv(const uint32_t* d_W_packed, const float* d_scales, const float* d_x, float* d_y, int M, int K, cudaStream_t stream);`
- **Semántica exacta:**
  - `W_packed`: `[M, K / 16]` `uint32_t`, 16 pesos de 2 bits por palabra (LSB primero): `00 -> 0.0f`, `01 -> +1.0f`, `10 -> -1.0f`, `11 -> 0.0f`.
  - `scales`: `[M, K / 128]` `float` (una escala por cada grupo de 128 pesos consecutivos).
  - `x`: `[K]` `float`, `y`: `[M]` `float`. `K` es múltiplo de `128`, `M` puede no ser múltiplo de `256` (p. ej. `1025`).
- **Métrica física principal:** `GFLOP/s` efectivos medios en `(4096x2048)` y `(2048x4096)` (`higher_is_better: true`).
- **Quality gate obligatorio:** `max_abs_err <= 1e-2` frente a referencia CPU FP64 en `(4096x2048)`, `(2048x4096)` y `(1025x2048)`.
- **Umbral mínimo de mejora (`--min-gain-pct`):** `2.5 %`.

## 2. Límites físicos del hardware (GTX 1050 `sm_61`, 2 GB VRAM)

- Arquitectura **Pascal (`sm_61`)**: `5` SMs (`640` CUDA cores), `48 KB` shared memory/SM, ancho de banda teórico `~112 GB/s`.
- Sin Tensor Cores, sin `__dp4a` necesario si trabajas en FP32, sin `wmma`.
- El problema de GEMV (`batch = 1`) está **limitado por ancho de banda de memoria global** y por **latencia de acceso no coalescente** en el baseline (1 hilo por fila lee `W_packed` con stride `K/16`).

## 3. Hipótesis físicas permitidas

1. **Coalescencia con un warp por fila (o sub-warp):** asignar 1 warp (`32` hilos) por fila `m` para que los 32 hilos lean palabras `uint32_t` contiguas de `W_packed[m, ...]` (transacción de 128 bytes coalescente) y reduzcan con `__shfl_down_sync(0xffffffff, val, offset)`.
2. **Cargas vectorizadas (`uint4` / `float4`):** leer `4 x uint32_t` (64 pesos) o `float4` de `x` por transacción para saturar el bus de memoria de `sm_61`.
3. **Cacheo de `x` en `__shared__` o `__ldg()`:** aprovechar que `x[K]` se reutiliza en todas las filas `M` dentro de un bloque (o usar `__ldg(&x[...])` por la caché de solo lectura de Pascal).
4. **Decodificación sin ramas (branchless bit-twiddling / `lop3` / LUT):** sustituir los condicionales `(code == 1u) ? ...` por aritmética entera/float sin divergencia de warp.

## 4. Callejones sin salida prohibidos

- Cambiar la firma de `launch_ternary_gemv`, omitir el último elemento cuando `M` no es múltiplo del tamaño de bloque, o usar memoria fuera de límites.
- Cachear resultados entre llamadas o especializar ramas para `M=4096`/`2048`/`1025`.
- Modificar archivos fuera de `b1_2_cuda_gemm/ternary_gemv_kernel.cu`.
