# B3.4 (Fase 2) — Optimización CUDA `sm_61` `PQ2_0 + Q8_1 __dp4a` para verificación especulativa MTP (`ncols = 2, 3, 4`)

Optimización autónoma auditada (`research_chatroom/orchestrator.py`, **`0,9524 EUR`**, 34 llamadas API) de la ruta `ncols ∈ {2, 3, 4}` del kernel CUDA `PQ2_0 + Q8_1` (`sm_61`) sobre **`Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf`**, partiendo de nuestro campeón de Fase 1 (`R=2` en `ncols=1`, `tg128 = 49,25 tok/s`).

> **Fork compilable en GitHub (`PrismML-Eng/llama.cpp` + Pascal `sm_61`):** [`TheUnixRoot/llama.cpp` (`prism` @ `14bb12d`)](https://github.com/TheUnixRoot/llama.cpp/tree/prism) — incluye [`ggml/src/ggml-cuda/pq2_0_mtp_pascal.cuh`](https://github.com/TheUnixRoot/llama.cpp/blob/prism/ggml/src/ggml-cuda/pq2_0_mtp_pascal.cuh), el kernel `R=2` para `ncols=1`, el port base Pascal y [`PASCAL_SM61_OPTIMIZATIONS.md`](https://github.com/TheUnixRoot/llama.cpp/blob/prism/PASCAL_SM61_OPTIMIZATIONS.md).

## Resumen de resultados medidos (GTX 1050 2 GB, Docker CUDA 12.6)

| Métrica | Baseline (`8c824ae`, bucle `w=0..3`) | Campeón (`0d5952a`, bucle único `c += 32`) | Cambio |
| :--- | :---: | :---: | :---: |
| **`MTP decode` (`dev`, `eval_sealed_mtp.py`)** | `58,50 tok/s` (`74,19 %` accept) | **`67,82 tok/s`** (`75,36 %` accept) | **`+15,93 %`** |
| **`MTP decode` (`heldout`, `eval_heldout_mtp.py`)** | `53,94 tok/s` (`61,50 %` accept) | **`62,87 tok/s`** (`62,26 %` accept) | **`+16,56 %`** |
| **Microbench `ncols = 2` (formas 4B)** | `641,54 GFLOP/s` | **`762,18 GFLOP/s`** | **`+18,80 %`** |
| **Microbench `ncols = 3` (formas 4B)** | `1082,00 GFLOP/s` | **`1357,55 GFLOP/s`** | **`+25,47 %`** |
| **Microbench `ncols = 4` (formas 4B)** | `1021,61 GFLOP/s` | **`1407,10 GFLOP/s`** | **`+37,73 %`** |
| **Registros `ptxas` (`c2 / c3 / c4`, 0 spills)** | `96 / 128 / 128` | **`64 / 95 / 96`** | `-25 %` pico reg. |
| **`tg128` (`ncols = 1`, congelado `R=2`)** | `49,25 tok/s` | `49,29 tok/s` | sin regresión |
| **`pp512` (prefill `mmq`/cuBLAS)** | `299,55 tok/s` | `299,42 tok/s` | sin regresión |
| **`KLD ub1 / ub2 / ub3 / ub4 / ub512`** | `2e-4 / 0 / 0 / -1e-6 / 0` | `2e-4 / 2,2e-4 / 2,2e-4 / 2,1e-4 / 0` | `<= 2,2e-4` (`>= 99,1 %` Top-1) |

Datos completos en [`artifacts/b3_4_pq2_mtp_results.json`](../artifacts/b3_4_pq2_mtp_results.json) y el comparativo global en [`INFORME_RESULTADOS.md`](../INFORME_RESULTADOS.md).

## Por qué funcionó (`0d5952a`) y qué falló en Pascal GP107

1. **Qué causaba el cuello de botella en `ncols = 2..4`:** el kernel heredado dividía el lazo en un bucle externo `#pragma unroll` `w = 0..3` con un segundo juego de acumuladores `v[R][ncols]` y paso `c += 128`, consumiendo **`96 / 128 / 128` registros** en `<2 / 3 / 4>` (`<= 2` warps activos en muchos casos por bloqueo de 128 registros en GP107).
2. **Cambio ganador (`pq2_0_mtp_pascal.cuh`, commit `0d5952a`):** eliminar `v[R][ncols]` y el bucle `w`, iterando `for (int c = lane; c < nchunk; c += 32)` con `#pragma unroll 1` y acumulando directo en `s[R][ncols]`. La presión de registros cayó a **`64 / 95 / 96`** (`0 spills`), subiendo entre **`+18,8 %` y `+37,7 %`** en microbench aislado y **`+16,6 %`** en `heldout` con tasa de aceptación casi constante (`61,50 % -> 62,26 %`).
3. **Qué descartaron los 9 experimentos revertidos:**
   - Bajar a `R = 2` (`-12,26 %` y `-18,92 %`) pierde demasiada reutilización de activaciones `Q8_1` cuando hay `2..4` columnas simultáneas.
   - Forzar `__launch_bounds__(128, 8)` derramó `15.340` bytes de *spills* a memoria local (`-62,77 %`).
   - `#pragma unroll 2` (`-4,91 %`), `R = 8` en `ncols = 2` (`+0,06 %`), `64` hilos/CTA (`+0,38 %`) y reducción transpuesta xor-shuffle (`+1,03 %`) no superaron el *ratchet* del `+2,5 %`.

## Estructura y reproducibilidad

- [`pq2_0_mtp_pascal.cuh`](pq2_0_mtp_pascal.cuh): template único `mul_mat_vec_pq2_0_mtp<ncols>` (`2 <= ncols <= 4`, `ncols == 1` intacto en `ggml-cuda.cu` con `R=2`).
- [`eval_pq2_mtp_harness.cu`](eval_pq2_mtp_harness.cu): microbenchmark `GFLOP/s` y paridad numérica para `ncols = 2, 3, 4` sobre formas de `Bonsai-2-4B`.
- [`eval_sealed_mtp.py`](eval_sealed_mtp.py) y [`eval_heldout_mtp.py`](eval_heldout_mtp.py): oráculo sellado (dev MTP + `llama-bench` + KLD `ub=3` + `ptxas`) y validador heldout independiente (KLD `ub=1,2,3,4,512` + servidor MTP sobre 3 prompts + coherencia greedy).
- [`program_pq2_mtp.md`](program_pq2_mtp.md): programa de hipótesis físicas GP107.

```bash
# Tests unitarios offline (sin GPU)
python -m unittest tests/test_pq2_mtp_eval.py -v

# Validación en GPU (GTX 1050 con Docker sm_61 libre de otros procesos CUDA)
python b3_4_pq2_mtp_ncols24/eval_sealed_mtp.py --target-file b3_4_pq2_mtp_ncols24/pq2_0_mtp_pascal.cuh
python b3_4_pq2_mtp_ncols24/eval_heldout_mtp.py --target-file b3_4_pq2_mtp_ncols24/pq2_0_mtp_pascal.cuh
```
