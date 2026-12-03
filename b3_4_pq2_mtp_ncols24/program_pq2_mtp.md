# Programa de optimización: kernel CUDA `PQ2_0 + Q8_1` (`ncols = 2, 3, 4`) para MTP en Pascal (`sm_61`)

## 1. Arquitectura objetivo y restricciones físicas (GTX 1050, GP107)

- **GPU:** NVIDIA GeForce GTX 1050 (`sm_61`, Pascal GP107), **5 SMs**, **640 cores** (`128` cores/SM), instrucción entera **`__dp4a`** (4× `int8` multiply-accumulate por ciclo), **112 GB/s GDDR5** (bus 128-bit), **2048 MiB VRAM**, sin Tensor Cores.
- **Presupuesto de registros en GP107:** 65 536 registros de 32 bits por SM (máx. 2048 hilos/SM -> **32 regs/hilo** para ocupación 100 %, **64 regs/hilo** para ocupación 50 %). Superar ~64 registros/hilo reduce drásticamente los warps activos en 5 SMs o provoca **`local memory spills`**.
- **Archivo único mutable (`--target-file`):** `b3_4_pq2_mtp_ncols24/pq2_0_mtp_pascal.cuh`.

---

## 2. Baseline a batir (`bin-prism-chatroom`, `43f31f4+pascal+chatroom_r2`)

- **Modelo:** `Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf` (`1205,1 MiB`, `PQ2_0` group-128: `half d` + 32 bytes `qs` = 34 B/bloque de 128 pesos, activaciones `GGML_CUDA_Q8_1_PQ2`).
- **Métricas reales actuales en GTX 1050 (`-ngl 99 -fa on`):**
  - `tg128` (`ncols == 1`, ruta `R=2` congelada en `ggml-cuda.cu`): **`49,25 tok/s`** (`514,7 GFLOP/s`; stock PrismML `32,10 tok/s`).
  - `pp512` (`ncols >= 8` / MMQ / cuBLAS): **`301,09 tok/s`**.
  - **`llama-server` MTP decode (`--spec-type draft-mtp`, n_max=2):** **`56,22 tok/s`** (solo **`+7,2 %`** sobre stock `52,46 tok/s`, `draft_accept ≈ 70,5 %`).

---

## 3. Diagnóstico físico: por qué `ncols = 2, 3, 4` rinde por debajo de su potencial

1. **En `ncols = 1`** estamos limitados por ancho de banda leyendo ~1,2 GB de pesos `PQ2_0` por token; bajar de `R = 4` a `R = 2` redujo registros a la mitad y disparó `tg128` (`406 → 514 GFLOP/s`, `+53 %` de decode).
2. **En `ncols = 2, 3, 4`** (verificación especulativa de 2–3 tokens MTP y cabeza draft), el baseline `mul_mat_vec_pq2_0_mtp<ncols>` sigue usando **`R = 4`**:
   - Reserva **`float s[4][4] + float v[4][4]` = 32 registros** solo para acumuladores + `w0[4], w1[4], d2[4]` (12 regs) + vectores `int4 a0, a1` y punteros (`60–80+` registros/hilo). Con solo **5 SMs**, esto hunde la ocupación y provoca contención en caché/spills.
   - A nivel físico, leer y desempaquetar cada bloque `block_pq2_0` **una sola vez** y multiplicarlo mediante `__dp4a` contra `2..4` columnas `Q8_1` compartidas **divide el tráfico de pesos por token entre `2` y `4`**.
   - Además, los 4 warps de cada CTA procesan exactamente el mismo subconjunto `c = 32*w + lane` en cada iteración: sin caché en `shared memory` pequeña, los 4 warps recargan redundantemente los mismos `a0, a1, ds` de las `C` columnas desde L1/global.

---

## 4. Hipótesis prioritarias a explorar

1. **Especialización por `ncols ∈ {2, 3, 4}` con `R = 1` y `R = 2` filas por warp:**
   Reutilizar cada peso `PQ2_0` desempaquetado (`w0, w1, d2`) en registros o variables escalares a través de las `C` columnas con `__dp4a`, bajando de `R = 4` a `R = 2` o `R = 1` para mantener registros `< 64` y `0 spills` en `ptxas`, elevando la ocupación de los 5 SMs.
2. **Pre-carga coalescente de activaciones `Q8_1` (en registros o `shared memory` compacta):**
   Compartir o precargar de forma coalescente los `C` bloques `Q8_1` (`128` threads × `36 B` o por paso `w`) cuando varios warps/filas del mismo bloque procesan las mismas columnas `c`.
3. **Ajuste de `warps_per_block`, `__launch_bounds__` y umbral de despacho (`pq2_0_mtp_accepts_ncols`):**
   Probar `2` vs `4` vs `8` warps/CTA, `__launch_bounds__(threads, minBlocksPerMultiprocessor)` y evaluar si conviene cubrir `ncols <= 4` o extender hasta `<= 8`, comprobando explícitamente que **`pp512 >= 295,0 tok/s`**.
4. **Control de desenrollado del bucle `k` y reducción warp-shuffle empaquetada:**
   Reducir la huella viva de acumuladores `v[R][C]` vs `s[R][C]` (o fusionar acumulaciones preservando orden/tolerancia `KLD <= 5e-4`) y compactar `__shfl_down_sync` para las `R × C` salidas sin barreras innecesarias.

---

## 5. Prohibiciones estrictas y gates de aceptación

- **Prohibido** modificar nada fuera de `b3_4_pq2_mtp_ncols24/pq2_0_mtp_pascal.cuh`.
- **Prohibido** tocar o interceptar **`ncols == 1`** (la ruta `R=2` en `ggml-cuda.cu` es inmutable; `tg128` debe mantenerse **`>= 48,0 tok/s`**).
- **Prohibido** degradar **`pp512 < 295,0 tok/s`** o la aceptación MTP (**`mtp_accept_pct < 68,0 %`**).
- **Corrección numérica obligatoria:** `kld_ub3 <= 5e-4` y `same_top_ub3 >= 99,0 %` contra `bin-prism` nativo (y en Auditoría también `ub = 1, 2, 3, 4, 512`), cero errores CUDA, `NaN` o `Inf`.
- **Prohibido** cambiar parámetros de sampling, draft MTP (`--spec-draft-*`), ni desactivar la rotación Hadamard / cuantización `Q8_1`.
