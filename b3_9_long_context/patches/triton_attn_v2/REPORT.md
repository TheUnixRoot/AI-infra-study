# Kernel Triton SM89 FP8-KV prefill: presión de registros (v2)

Estado: **solo código, sin medir**. Nada de este informe sale de una ejecución nueva; las cifras
"medidas" son las de `artifacts/probe_3i.json` (brazo D). Las demás son **estimaciones** marcadas *(supuesto)*.

## 1. Interpretación del volcado

Clave constexpr `... 16, 256, 4, 16, 64` = `PAGE_SIZE=16, HEAD_SIZE=256, G=4, BLOCK_T=16, BLOCK_N=64`
→ `BLOCK_M = 16·4 = 64` filas, `num_warps=4` (128 hilos), `num_stages=2`.
Medido: `n_regs 255, n_spills 120–142, shared 56–72 KB`.

## 2. Presupuesto de registros por hilo (config actual, 128 hilos)

Registro = 4 B. Fórmula: `elementos · bytes / 4 / hilos`.

| Tensor vivo | Forma | Tipo | Regs/hilo |
| :--- | :--- | :--- | ---: |
| `acc` (vivo todo el bucle) | 64×256 | fp32 | **128** |
| `q_op` (vivo todo el bucle) | 64×256 | bf16 | **64** |
| `s` / `p` | 64×64 | fp32 (+ `p` bf16) | 32 (+16) |
| `m_i, l_i, row_scale, pos, alpha, m_new` | 64 filas (2 filas/hilo en layout mma) | fp32/i32 | ~12 *(supuesto)* |
| tile K convertido a bf16 (operando B) | 256×64 | bf16 | 64 |
| tile V convertido a bf16 | 64×256 | bf16 | 64 |
| punteros/índices (`base`, `page`, `tok`, máscaras) | vectorizados a 16 B | i64 | ~15–25 *(supuesto)* |

Solo lo persistente (`acc + q`) ya son **192/255**. En la ventana de `QKᵀ` coinciden `q` (64) + K bf16
(64) + `s` (32) → 352 con `acc`; en `P·V` coinciden `acc` (128) + V bf16 (64) + `p` (16) + `q` (64) → 272.
Cualquiera de las dos fases supera 255 → ptxas fija el tope 255 y vuelca 120–142 registros a memoria
local (≈ el exceso calculado), dentro del bucle caliente sobre 77k–128k claves → la lentitud medida.
Con 255 regs × 128 hilos = 32 640 regs → como mucho 2 CTA/SM; los spills dominan.

## 3. Rediseño (paramétrico: `block_t, warps, stages, dv_split, block_dk, block_n`)

1. **Q fuera de registros** (opción c): `QKᵀ` se reduce en trozos de D (`BLOCK_DK`) y cada trozo de Q se
   relee (golpe en L1/L2: 64×64×2 B = 8 KB por trozo). Triton no deja fijar Q en smem a mano; releer es el
   equivalente práctico. Elimina los 64 regs de `q` y deja el operando K en `BLOCK_DK×BLOCK_N`.
   `block_dk=256` reproduce el kernel viejo (referencia con spills en el barrido).
2. **Dividir D de V** (opción a): `DV_SPLIT` programas por tile de filas, cada uno con `acc[BLOCK_M, D/DV_SPLIT]`.
   `QKᵀ` necesita D completo, así que S se **recalcula** en cada mitad: FLOPs totales ×1,5 con `dv_split=2`
   (QKᵀ es la mitad) y lecturas de K ×2. Solo compensa si la ocupación lo paga.
3. **BLOCK_M y warps** (opción b): `block_t` 4/8/16/32 → 16/32/64/128 filas; 4 u 8 warps.
4. **num_stages 1–3** (opción d). 5. **GQA sin empaquetar** (e): el kernel siempre agrupa G cabezas en M;
   `block_t=4` (16 filas, 4 tokens) es el proxy de "menos empaquetado". No se implementó un camino 1-cabeza-por-CTA
   porque multiplicaría ×4 las lecturas de K/V, que es justo lo que el empaquetado ahorra.

Estimación por hilo *(supuesto)*:

| cfg (bt,w,st,dv,dk,bn) | hilos | acc | s+p | K trozo | V bf16 | resto | total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,4,2,1,256,64 (viejo) | 128 | 128 | 48 | 64 | 64 | 64 (q)+~20 | >255 → spill |
| **16,8,2,1,64,64 (defecto)** | 256 | 64 | 24 | 8+8 (q) | 32 | ~25 | **~160** |
| 16,4,2,2,64,64 | 128 | 64 | 48 | 16+16 | 32 | ~25 | ~200 |
| 8,4,2,1,64,64 | 128 | 64 | 24 | 16+8 | 64 | ~25 | ~200 |

Defecto elegido: **`16,8,2,1,64,64`** (mismas 64 filas que FA2 hdim256, sin recomputar S, acc a 64 regs,
1 CTA de 8 warps/SM; 2 CTA/SM si ptxas baja de 128 regs). Es una predicción: el barrido manda.

## 4. Barrido y selección

`SWEEP=1` (o `run_sweep.py`) recorre `SWEEP_CFGS` (16 configs × bf16/fp8-QK) en 80k y 128k (páginas 64 y 1088),
y por fila imprime `sweep {...}` con `n_regs, n_spills, shared, ms, max_vs_default`. `BEST_CFG=` = config bf16-QK
con **0 spills en todos los casos**, diferencia ≤ 2 ulp bf16(8) frente a la config por defecto (que debe pasar el
criterio de exactitud del test, sin cambios) y menor tiempo sumado 80k+128k. `run_sweep.py` además imprime
`KERNEL_STATS` (todas las variantes compiladas) y `DEFAULT_CFG`.

## 5. Integración

Sin cambios de política: opt-in `VLLM_SM89_FP8KV_PREFILL_TRITON=1|fp8qk`, fallback al camino v2
(descuantizar + FA2). Config: `VLLM_SM89_FP8KV_TRITON_CFG="bt,w,st[,dv,dk,bn]"` (los campos que falten toman el defecto;
los valores viejos de 3 campos siguen valiendo).

## 6. Riesgos / supuestos

- Los conteos asumen el layout mma v2 de Triton (acumulador repartido uniformemente) y punteros vectorizados a 16 B
  (Triton especializa `s_c==1`). Si ptxas no reaprovecha registros entre fases, el total sube.
- `shared` real depende de si Triton guarda K/V en smem como fp8 o bf16; no se ha medido.
- Objetivo a batir: v2 ~50 ms/capa a 80k. Si ninguna config sin spills lo bate, el camino Triton se queda apagado.
