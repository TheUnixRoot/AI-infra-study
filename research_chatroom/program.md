# Programa de Investigación Autónoma (`research_chatroom` · GEMV Ternario PyTorch+CUDA `sm_61`)

> **SOLO EDITABLE POR HUMANOS.** El Worker y el Auditor leen este archivo como contrato inmutable de la sesión.

## 1. Objetivo y métrica única

- **Archivo objetivo (`--target-file`):** `b1_2_cuda_gemm/ternary_gemv_torch.py`
- **Firma obligatoria (no cambiar):**
  `def ternary_gemv(W_packed: torch.Tensor, scales: torch.Tensor, x: torch.Tensor) -> torch.Tensor:`
- **Semántica exacta:**
  - `W_packed`: `[M, K // 16]` `torch.int32` en CUDA, 16 pesos de 2 bits por palabra (LSB primero): `00 -> 0.0`, `01 -> +1.0`, `10 -> -1.0`, `11 -> 0.0`.
  - `scales`: `[M, K // 128]` `torch.float32` en CUDA (una escala por cada grupo de 128 pesos consecutivos).
  - `x`: `[K]` `torch.float32` en CUDA; devuelve `y` `[M]` `torch.float32` en CUDA.
- **Métrica física principal:** `GFLOP/s` efectivos medios en `(4096x2048)` y `(2048x4096)` (`higher_is_better: true`).
- **Quality gate obligatorio:** `max_abs_err <= 1e-2` frente a referencia FP64 en `(4096x2048)`, `(2048x4096)` y `(1025x2048)`.
- **Umbral mínimo de mejora (`--min-gain-pct`):** `2.5 %`.

## 2. Límites físicos del hardware (GTX 1050 `sm_61`, 2 GB VRAM)

- VRAM total: **2 GB**. Evitar copias gigantes o buffers intermedios innecesarios en FP32 (`[M, K]` FP32 para `4096x2048` son 32 MiB; mejor operar en `int8`/`float16` o por bloques/reducción directa).
- Arquitectura **Pascal (`sm_61`)**: PyTorch `2.14.1+cu126`, sin `torch.compile`/Triton (`sm_80+`).

## 3. Hipótesis físicas permitidas

1. **Vectorizar el desempaquetado sin bucle Python:** usar broadcasting de shifts `arange(0, 32, 2)` en una sola operación o `view(torch.uint8)` (4 pesos por byte) para reducir lanzamientos de kernels de 16 a 1.
2. **Reducir tráfico de memoria con `x` pre-escalado o reducción por grupo sin materializar `[M, K]` FP32:** multiplicar cada grupo de `128` en `x` antes o reducir sobre la dimensión de grupo `128` con `sum`/`einsum`/`bmm` evitando escribir `[M, K]` FP32 completo a VRAM.
3. **Aritmética entera / LUT compacta (`uint8` → `int8`/`float32`):** sustituir doble `torch.where` por tabla de búsqueda de 256 entradas (`uint8` → 4 pesos de una vez) o fórmula entera `(code & 1) - (code >> 1)` en `int8`/`float32`.
4. **Reducir conversiones y copias:** evitar `.reshape(...)` que fuercen `.contiguous()`.

## 4. Callejones sin salida prohibidos

- Usar `torch.compile` o Triton (no soportado en `sm_61`).
- Cachear resultados entre llamadas o especializar ramas para `M=4096`/`2048`/`1025`.
- Modificar archivos fuera de `b1_2_cuda_gemm/ternary_gemv_torch.py`.
