# Informe de resultados: prácticas B1.1, B1.2, B1.3, B2.1, B3.1b, B3.2e y B3.8

Learning path MLOps / ML Engineer (AI Infra). Repositorio: `TheUnixRoot/AI-infra-study`.
Todas las cifras proceden de los artefactos de `artifacts/` generados por los runners reales del repo.
Ninguna es simulada salvo que se indique explícitamente en analítica teórica.

## 1. Entorno de ejecución

| Elemento | Valor |
| :--- | :--- |
| GPU | NVIDIA GeForce GTX 1050, Pascal GP107, `sm_61`, 2 GB GDDR5 (~112 GB/s teóricos) |
| Host | Windows 10, driver NVIDIA 581.57 |
| B1.1, B2.1 | Python 3.11 + PyTorch 2.14.1+cu126 en una venv del repo (Windows) |
| B1.2 | Contenedor Docker Linux (`Dockerfile` del repo): CUDA 12.6 (nvcc 12.6.85), GPU por WSL2 |
| B1.3 | Python 3.11 + PyTorch 2.14.1+cu126 (Windows) con Nsight Systems 2024.5.1 nativo de Windows |
| B3.1b | Contenedor Docker CUDA 12.6 (`ai-infra-study:llama-cuda12.6`, `sm_61`): `ggml-org/llama.cpp` (`ca123ba`) y `PrismML-Eng/llama.cpp` (`43f31f4`) |

## 2. B1.1: Strides y coste de `.contiguous()` (PyTorch)

Matriz FP32 2048×2048 (16 MiB), 20 warmup + 50 iteraciones con CUDA events.

| Operación | Latencia GPU | Tráfico DRAM | Ancho de banda efectivo |
| :--- | :---: | :---: | :---: |
| `y = x.transpose(0,1)` | 0,0035 ms | 0 B (misma `data_ptr`, solo cambian los strides) | no aplica |
| `z = y.contiguous()` | 1,004 ms | 33,55 MB (16,78 MB leídos + 16,78 MB escritos) | **33,4 GB/s = 29,8 % de 112 GB/s** |
| `x.clone()` (baseline secuencial) | 0,366 ms | 33,55 MB | **91,8 GB/s = 81,9 %** |

Prueba adicional con 8192×8192 (256 MiB): `clone()` 92,7 GB/s (83 %) frente a `t().contiguous()` 8,2 GB/s (**7 %**).

Lectura: el transpose es solo metadatos. La GPU **sí** sostiene ~92 GB/s en una copia coalescida (el ~82 % del
pico, coherente con cuBLAS a ~87 % del pico FP32 y con los kernels element-wise de B1.3, ~93 GB/s según nsys).
La copia transpuesta es 2,7× más lenta con 2048² y 8× con 8192² porque lee por filas y escribe por columnas
(accesos no coalescidos), no por un problema de hardware ni de overhead de lanzamiento (el ideal a 112 GB/s
serían 0,30 ms y `clone` mide 0,37 ms). El runner de B1.1 incluye ahora el baseline `clone()`.

## 3. B1.2: CUDA C++ (coalescencia, tiling y warp shuffles)

GEMM FP32 comparado con cuBLAS (50 iteraciones medidas, todas las verificaciones numéricas PASS).

| Kernel | 1024³: ms / GFLOP/s | 2048³: ms / GFLOP/s | Speedup vs naive (2048³) |
| :--- | :---: | :---: | :---: |
| `gemm_naive` | 73,5 / 29,2 | 714,6 / 24,0 | 1,00× |
| `gemm_coalesced` | 18,0 / 119,6 | 148,6 / 115,6 | 4,81× |
| `gemm_smem_tiled` | 7,6 / 283,0 | 61,1 / 281,2 | 11,69× |
| `cublasSgemm` (referencia) | 1,4 / 1563,7 | 10,6 / 1627,1 | 67,68× |

Softmax 1024×1024 (4 MiB):

| Kernel | Latencia | BW efectivo | Error máx. vs CPU |
| :--- | :---: | :---: | :---: |
| 3 pasadas (warp shuffle) | 0,1752 ms | 47,9 GB/s | 1,9e-9 |
| Online 1 pasada (warp shuffle) | 0,1339 ms | 62,7 GB/s | 2,8e-9 |

Lectura: cada mejora (coalescencia, tiling en shared memory) aumenta GFLOP/s de forma medible, que es el objetivo
del "Done" del temario. cuBLAS alcanza 1627 GFLOP/s (~87 % del pico FP32 de ~1862), así que la GPU rinde con
normalidad. El mejor kernel propio llega a ~17 % de cuBLAS. Softmax online: 1,31× más rápido y numéricamente equivalente.

Discrepancia con el README original (naive 2048³ ~95 ms / 180 GFLOP/s; tiled ~14 ms / 1218 GFLOP/s): **no se explica por
el tamaño de matriz**. Se mide en 1024³ (73,5 ms, 29 GFLOP/s) y en 2048³ (714,6 ms, 24 GFLOP/s); ninguno se acerca a
180 GFLOP/s. Además un tile 32×32 sin register blocking que alcanzase 1218 GFLOP/s (72 % de cuBLAS) es inverosímil en
Pascal. Esas cifras del README eran proyecciones no medidas y se han sustituido por las medidas.

## 4. B1.3: Profiling de antipatrones (CUDA events + trazas nsys reales)

Tensor 2048×2048, 200 operaciones element-wise, 20 iteraciones (+5 warmup). Trazas con Nsight Systems 2024.5.1
nativo de Windows. Las tablas `nsys stats` (nvtx, API CUDA, kernels, memoria) están en
`artifacts/b1_3_nsys_stats.txt`. Los `.nsys-rep` no se versionan: embeben las variables de entorno del proceso
(pueden contener secretos) y se regeneran con `b1_3_profiling/run.sh`.

| Métrica | BAD | OPT | Mejora |
| :--- | :---: | :---: | :---: |
| Transferencia H2D | 3,71 ms (pageable, síncrona) | 1,78 ms (`pin_memory` + `non_blocking`) | **2,08×** |
| Cómputo element-wise (200 ops, 600 kernels) | 218,2 ms | 218,1 ms | 1,00× |
| Tiempo de paso total | 223,1 ms | 220,7 ms | **1,01×** |

Datos de `nsys stats` (`cuda_gpu_kern_sum`): 3 tipos de kernel (`mul`, `add`, `clamp`) × 5000 instancias
(200 ops × 25 pasos), ~362 µs cada uno. Cada kernel mueve 33,5 MB, es decir ~93 GB/s: el cómputo está limitado por
ancho de banda DRAM, no por el lanzamiento (coste de lanzamiento estimado ~2 ms frente a 217 ms de GPU).

Notas de interpretación:
- El único antipatrón con mejora clara en el paso es B (`pin_memory`): −1,9 ms.
- La "sincronización" de BAD (210 ms) **no es coste de `.item()`**: es el tiempo que la CPU espera al cómputo ya
  encolado. Quitar `.item()` no reduce el tiempo total aquí porque el cómputo domina (99 %, Ley de Amdahl).
- Antipatrón C (muchos kernels diminutos) **no se corrige**: la fusión con `torch.compile` exige Triton (CC ≥ 7.0) y
  la GTX 1050 es 6.1. El temario deja Triton para B1.4 (cloud).

## 5. B2.1: Aritmética del KV-cache (CPU, analítico)

Secuencia 8192, `gpu_mem_util=0.90`, overhead 2 GB. Fórmula GQA: 2·L·n_kv·d_head·bytes; MLA (DeepSeek):
L·(kv_lora_rank + qk_rope_head_dim)·bytes. Peticiones concurrentes máximas (8k tokens):

| Modelo | Precisión (pesos + KV) | KV/token | KV/secuencia | L40S 48 GB | H100 80 GB |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Llama-3-8B (GQA) | FP16 + FP16 | 128 KiB | 1,00 GiB | 26 | 55 |
| Llama-3-8B | FP8 + FP16 | 128 KiB | 1,00 GiB | 33 | 62 |
| Llama-3-8B | FP8 + FP8 | 64 KiB | 0,50 GiB | 67 | 125 |
| Qwen2.5-72B (GQA) | FP16 + FP16 | 320 KiB | 2,50 GiB | 0 (OOM pesos) | 0 (OOM pesos) |
| Qwen2.5-72B | FP8 + FP16 | 320 KiB | 2,50 GiB | 0 (OOM pesos) | 0 (< 1 secuencia) |
| Qwen2.5-72B | FP8 + FP8 | 160 KiB | 1,25 GiB | 0 (OOM pesos) | 1 |
| DeepSeek-V3 (MLA) | cualquiera | 68,6 / 34,3 KiB | 0,54 / 0,27 GiB | 0 (pesos 625–1250 GiB) | 0 (necesita 9–18 H100 solo para pesos) |

Lectura: FP8 en el KV-cache duplica la concurrencia; MLA (DeepSeek-V3) usa ~4,7× menos KV/token que Qwen2.5-72B (GQA).
Los valores de Llama-3-8B coinciden con el cálculo manual (128 KiB/token).

## 6. Limitaciones y problemas encontrados

1. **nsys en WSL2 no sirve con esta GPU.** Con `CuptiUseRawGpuTimestamps=false` la captura ya no aborta, pero el
   importador falla con `Unrecognized GPU UUID` (WSL2 no expone la identidad de la GPU). La versión 2024.5.1 sí soporta
   Pascal; el bloqueo es WSL2. Solución aplicada: Nsight Systems 2024.5.1 **nativo de Windows**, que traza CUDA
   correctamente. `perf` no existe en Windows ni funciona en el kernel de WSL2 (queda para Linux nativo / cloud).
2. **Triton/ncu no disponibles** en sm_61 (previsto por el temario: B1.4 en cloud).
3. **Cifras del README original no reproducidas** (proyecciones, no medidas): ya sustituidas por valores medidos.
   Causa descartada: throttling (cuBLAS a ~87 % del pico) y tamaño de matriz (ver sección 3).
4. **Defectos del código corregidos durante la revisión:** `kv_calc.py` marcaba "OK" con 0 secuencias; `run.sh` de B1.2
   pasaba mal los flags a nvcc; los CSV/JSON de B1.2 no contenían medidas; B1.3 generaba trazas `.nsys-rep` y tablas
   nsys falsas, rellenaba con datos simulados el modo ausente, y su runner usaba `osrt` (solo Linux) con nsys de Windows.

## 7. Propuestas para trabajar a partir de aquí

- B1.4 (cloud, L4/L40S): fusión con Triton para cerrar el antipatrón C y comparar contra los 218 ms medidos; también
  `perf` y nsys en Linux nativo con el `Dockerfile` del repo (`--build-arg CUDA_ARCH=sm_89`).
- Ampliar B1.3 con un bucle con más trabajo de CPU por paso, para que la pérdida de solapamiento CPU-GPU causada por
  `.item()` sea visible en el tiempo total.
- Estudiar en B1.2 por qué `smem_tiled` se queda en ~17 % de cuBLAS (register blocking, vectorización).

---

## 8. B3.1b — Cuantización extrema con Hadamard y KV-Cache (`Qwen3.5-2B` vs `Ternary-Bonsai-2-2B`, Docker CUDA `sm_61`)

Resultados medidos en contenedor `ai-infra-study:llama-cuda12.6` (GTX 1050 2 GB VRAM, driver `581.57`, `-lm none -fa on`, `wikitext-2` 8 chunks × 512 tokens frente a `Qwen3.5-2B F16`, y `llama-bench` `reps=3`):

| Modelo | Quant | Tamaño (MiB) | Motor | `pp512` (tok/s) | `tg128` (tok/s) | VRAM Pico (MiB) | PPL | Mean KLD | SameTop (%) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | `F16` (`ngl=0`) | 3600,8 | `upstream` (`ca123ba`) | 281,11 | 5,69 | 1779,0 | 13,4057 | 0,0000 | 100,00 |
| Qwen3.5-2B | `Q4_K_M` | 1211,9 | `prism` (`43f31f4`) | 732,29 | 36,21 | 1899,0 | 13,9723 | 0,0421 | 89,36 |
| Qwen3.5-2B | `UD-IQ2_XXS` | 732,7 | `prism` (`43f31f4`) | 754,23 | 34,00 | 1430,0 | 25,9786 | 0,6836 | 58,53 |
| Qwen3.5-2B | `TQ1_0` | 686,5 | `prism` (`43f31f4`) | 35,18 | 13,47 | 1114,0 | 1.931.838 | 11,9529 | 0,05 |
| Ternary-Bonsai-2-2B | `Q2_0` | 521,4 | `prism` (`43f31f4`) | 771,06 | 67,00 | 1253,0 | 25,4773 | 0,5238 | 64,46 |
| Ternary-Bonsai-2-2B | `PQ2_0` | 493,3 | `prism` (`43f31f4`) | 769,51 | **70,10** | 1226,0 | 25,4773 | 0,5238 | 64,46 |
| Ternary-Bonsai-2-2B | `PTQ1_0` | 409,3 | `prism` (`43f31f4`) | 469,56 | 57,77 | 1180,0 | 25,4808 | **0,5233** | **64,80** |

![Pareto calidad vs compresión](artifacts/b3_1_pareto_quality.png)

![Throughput pp512 y tg128 en GTX 1050](artifacts/b3_1_speed_throughput.png)

![Consumo real de memoria: Disco vs VRAM vs RSS](artifacts/b3_1_memory_footprint.png)

### Hallazgos principales y ablación KV-Cache A/B/B0/C (`PrismML 43f31f4`)

1. **Hadamard evita el colapso ternario:** `Qwen3.5-2B TQ1_0` colapsa (`PPL 1,93M`, `KLD 11,95`), mientras `Ternary-Bonsai-2-2B` (`Q2_0`/`PQ2_0`/`PTQ1_0`) mantiene `PPL ~25,48` (`KLD ~0,523`), superando en tamaño, KLD y en `> 2×` de decode a `UD-IQ2_XXS`.
2. **Limitación `sm_61` en `PTQ1_0`:** en `mmq.cu` (`turing_mma_available`), el MMQ de `PTQ1_0` exige Turing+; en Pascal solo corre `mmvq-ptq1_0.cuh` ($\le 8$ columnas), obligando a `-b 8 -ub 8` en `llama-perplexity` para evitar OOM de desquantización `F16` en el `lm_head` compartido de 248k tokens (`PQ2_0` alcanza `70,1 tok/s` frente a `57,8 tok/s` en `PTQ1_0`).
3. **KV-cache en `PQ2_0` (6 capas de atención completa + 18 recurrentes GatedDeltaNet):**
   - **Calidad (`q4_0` vs `f16 = 25,4773`):** **Hadamard KV (`A`, `n_rot_k=256, n_rot_v=64`)** solo añade `+0,0311` PPL (`25,5083`) sin calibración externa; **Mean-Center KV (`B`, `LLAMA_ATTN_ROT_DISABLE=1` + `--kv-mean-center`)** añade `+0,0716` (`25,5489`), y **`q4_0` sin mitigar (`B0`)** sube a `+0,2181` (`25,6953`). La guarda del PR #53 rechaza mezclar el fichero de sesgo con rotación activa (`rc = 1`).
   - **Velocidad en Pascal (`sm_61`):** la FWHT KV apenas cuesta `0,4–0,7 tok/s` frente a `q4_0` sin rotación (`67,97` vs `68,45` a `d=0`; `50,56` vs `51,30` a `d=4096`), pero **`KV F16` (`65,92 tok/s` a `d=4096`) bate a `KV q4_0` en `+30 %`** al evitar desquantizar `q4_0` en una GPU sin Tensor Cores para un ahorro de solo `34,5 MiB` (`48 MiB` vs `13,5 MiB` a 4k tokens).

| Modelo | Modo | PPL | $\Delta$ PPL vs F16 | Mean KLD | `tg128` `d=0` | `tg128` `d=2048` | `tg128` `d=4096` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Bonsai2 PQ2_0` | **A. Hadamard KV (`q4_0`)** | 25,5083 | **+0,0311** | **0,5265** | 67,97 | 57,09 | 50,56 |
| `Bonsai2 PQ2_0` | **B. Mean-Center (`q4_0`, `ROT_DISABLE=1`)** | 25,5489 | +0,0716 | 0,5272 | 68,45 *(sin rot)* | 57,50 *(sin rot)* | 51,30 *(sin rot)* |
| `Bonsai2 PQ2_0` | **B0. Raw `q4_0` (sin mitig.)** | 25,6953 | +0,2181 | 0,5295 | — | — | — |
| `Bonsai2 PQ2_0` | **C. Control KV `f16`** | **25,4773** | 0,0000 | **0,5238** | **69,85** | **67,77** | **65,92** |

![Ablación KV-Cache: Calidad vs Profundidad](artifacts/b3_1_kv_ablation.png)

### Escalera de ablación Hadamard en `PQ2_0` (`N0 → N1 → N2 → N3 → N4`, `493,3 MiB`)

- **Test de Identidad F16 (`ngl=0`):** `F16 N1` (`block_size=1, identity`) obtiene `PPL = 13,4057` (`SameTop = 100,0 %`) y `F16 N2` (`block_size=512`, 151 tensores doblados incluyendo `token_embd` *tied* y `ssm_out`) obtiene `PPL = 13,4055` (`KLD = 0,0000`, `SameTop = 99,951 %`).
- **RTN (`amax` / `TWN`) en `PQ2_0` (`ngl=99`, `151 PQ2_0 + 169 F32`):**
  - Con el redondeo nativo `d = amax` de `quantize_row_pq2_0_ref`, colapsan tanto `N1a` sin rotación (`PPL = 3,49M`, `KLD = 12,58`) como `N2a` con Hadamard (`PPL = 2,80M`, `KLD = 12,40`).
  - Pre-proyectando cada bloque de 128 pesos a la retícula ternaria MSE-óptima (**TWN**), `N1b` baja `175×` hasta `PPL = 19.995` (`KLD = 7,33`, `SameTop = 1,23 %`) y Hadamard (`N2b`) reduce otras `2,86×` hasta `PPL = 6.992` (`KLD = 6,30`, `SameTop = 4,56 %`, `tg128 = 69,94 tok/s`).
- **Hadamard + GPTQ (`N3`, `N3A-1`, `N3A-2`) y duelo de prompts:**
  - Con **GPTQ secuencial por Cholesky** (`64 × 512 tokens`, `damp = 0,01`) sobre el híbrido 18 *Gated DeltaNet* + 6 *GQA* (`gptq_ternary.py`), la PPL cae **`119,8×`** frente a `N2b`: **`N3 F16` sin empaquetar (`ngl=0`) obtiene `PPL = 58,35` (`KLD = 1,5029`, `SameTop = 47,75 %`, `4,64 tok/s`, `3600,8 MiB`)** y **`N3 PQ2_0` (`ngl=99`) obtiene `PPL = 58,37` (`KLD = 1,5032`, `SameTop = 47,60 %`, `69,58 tok/s`, `493,3 MiB`)**, confirmando que `PQ2_0` añade solo `+0,023` PPL siendo `7,3×` más ligero y `15,0×` más rápido al decodificar.
  - Al diagnosticar la brecha `58,37 → 25,48`, restaurar solo `token_embd.weight` original en `Q6_K` baja `N3` a **`41,25` PPL** (`KLD = 1,1433`, `SameTop = 53,09 %`). Desacoplando **`token_embd` primero** (`--embd-damp 0,08`) + **objetivo asimétrico ridge** (`0,08`) + **`256 chunks` (`60 %` prosa/código + `40 %` chat con `<|im_start|>`, `<think>` reales)** todo empaquetado a `PQ2_0` (`493,3 MiB`):
    - **`N3A-1`:** baja hasta **`PPL = 53,12` (`KLD = 1,3776`, mediana `1,0187 → 0,8331`, `tg128 = 70,37 tok/s`)** y elimina los `6/10` EOS vacíos en el duelo (`0/10` vacíos). Con `--presence-penalty 1.0` cierra `[End thinking]` y emite `def binary_search`.
    - **`N3A-2`** (`+ actorder/static-groups + α* + Gauss-Seidel global fp16`): **`PPL = 54,42` (`KLD = 1,4286`, `SameTop = 47,50 %`, `tg128 = 70,17 tok/s`)** — recupera `Thinking Process:` + `[End thinking]` y clava el JSON exacto de la GTX 1050 en `--temp 0`, mientras `static-groups` cede `+1,30` PPL frente a la actualización dinámica de `N3A-1` porque Hadamard ya aplana la diagonal de $H$.
  - En conjunto, el salto restante **`53,12 → 25,48`** (`N4 Bonsai 2`, `10/10` respuestas coherentes en [`artifacts/b3_1_prompt_duel.json`](artifacts/b3_1_prompt_duel.json)) a igualdad exacta de bits (`493,3 MiB`) aísla cuantitativamente el valor del **post-entrenamiento QAT en TPU** sobre pesos y embeddings atados de 508M.

![Escalera de ablación Hadamard en PQ2_0](artifacts/b3_1_ablation_ladder.png)

Detalle completo, tabla completa por modelo (`PTQ1_0`, `Q4_K_M`, sonda `#21383`), explicación matemática y fuentes en [`b3_1_hadamard_bonsai/README.md`](b3_1_hadamard_bonsai/README.md).

## 9. B3.2e — Gemma 4 E2B ternario con Hadamard + GPTQ (receta N3A-1.5): resultado negativo

> Práctica completa, código, gates y lecciones: [`b3_2_gemma4_edge/README.md`](b3_2_gemma4_edge/README.md). Todos los datos: [`artifacts/b3_2_results.json`](artifacts/b3_2_results.json). Línea de investigación **cerrada con resultado negativo**.

**Qué se hizo.** Se llevó a `Gemma 4 E2B` (QAT F16 limpio, 35 capas, 20 con KV compartido, PLE) el pipeline PTQ de B3.1b: rotación Hadamard `B=512` + GPTQ ternario `g128` en orden lineal con $\alpha^*$ ponderado por $\mathrm{diag}(H)$, proyección asimétrica ridge `0,08` y refinado Gauss-Seidel (receta **N3A-1.5**), calibración mixta `256×512` tokens y empaquetado a `PQ2_0` con `token_embd`, `per_layer_token_embd` y proyecciones PLE protegidos en `Q6_K`.

| Verificación | Resultado |
| :--- | :--- |
| Gate de identidad F16 (Hadamard plegado, 8 chunks) | `KLD 4e-6`, `SameTop 99,90 %` |
| Paridad forward Python vs `llama.cpp` (96 y 640 tokens; el segundo ejercita SWA) | coseno mín. `0,99990`, top-1 `100 %` |
| GGUF cuantizado (`--verify-output`) | signos idénticos, 205 tensores ternarios g128, 336 intactos |
| Guardia `PQ2_0` | 205 `PQ2_0`, PLE y embeddings en `Q6_K`, 0 fugas |
| Corrida GPTQ completa | ~4,8 h (258 s/capa en 0–14; 675 s/capa en 15–34), Hessianos en CPU |

**Calidad medida** (32 chunks `wikitext-2-raw`, ctx 512, referencia F16 `PPL 38,28`; ambos candidatos con `-ngl 99` en la GTX 1050):

| Modelo | Fichero | PPL | Mean KLD | KLD p99 | SameTop | VRAM extra |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **N3A-1.5 `PQ2_0`** | 2,62 GiB | 71,09 | **1,106** | 6,53 | **56,7 %** | ~1,46 GiB |
| `Q4_0` oficial de Google | 3,12 GiB | 40,84 | 0,059 | 0,48 | 88,0 % | ~1,72 GiB |

![Calidad N3A-1.5 en Gemma 4 E2B](artifacts/b3_2_quality.png)

![Composición del fichero y VRAM medida](artifacts/b3_2_footprint.png)

![Deriva por capa y tiempo por capa](artifacts/b3_2_layer_trace.png)

![Empaquetado PQ2_0: coste del paso F16 a PQ2_0](artifacts/b3_2_packing_check.png)

**Conclusiones.**

1. El PTQ ternario pierde un `+86 %` de PPL y deja `SameTop 56,7 %`: **inutilizable** frente al `Q4_0` oficial, que también cabe en la GTX 1050. No se cumple el hito `H3` (`< 1 GB` y calidad usable).
2. **No es un bug del pipeline ni algo propio de Gemma:** con la misma receta `Qwen3.5-2B` dio `KLD 1,38` / `SameTop 47 %` (sección 8). El hueco hasta `Bonsai 2` (`KLD 0,52`) lo explica el post-entrenamiento QAT.
3. **El empaquetado no es la causa:** con 16 chunks, F16 N3A-1.5 `KLD 1,2246` / `53,41 %` frente a `PQ2_0` `1,2366` / `53,31 %` (`+1 %`).
4. `rel_err` por capa (subió a `0,27` y acabó en `0,017`) **no predijo** la calidad real; manda la `KLD` medida en `llama.cpp`.
5. `E4B` no se ejecutó: la condición previa (poca pérdida en `E2B`) no se cumplió.

**Limitaciones.** Wikitext-2 con 32 chunks (16 en el diagnóstico de empaquetado) mide perplejidad y KLD, no `GSM8K`/`IFEval`/tool-calls (no se lanzaron al ser la KLD ya inviable). La rama `k_eq_v` del pipeline no se ejercitó (E2B no la usa). El PPL del modo KLD de la referencia sale ~2 % por debajo del real (logits guardados comprimidos), por lo que se compara siempre contra el PPL real del F16. No se midió `tok/s` ni `mWh/token`.

## 10. B5.6 — Plataforma ML *self-service* en CPU (API + SDK, torchrun elástico, Ray Train)

Lab [`b5_6_ml_platform_lab/`](b5_6_ml_platform_lab/README.md), ejecutado el 2026-11-30 en el portátil (Windows 10, Python 3.11, CPU, sin GPU):
`torch 2.14.1`, `ray 2.60.1`, `fastapi 0.165.0`. Datos en [`artifacts/b5_6_smoke.json`](artifacts/b5_6_smoke.json) y
[`artifacts/b5_6_full.json`](artifacts/b5_6_full.json). Modelo diminuto con datos sintéticos y semillas fijas: mide **el ciclo de vida**
(caída → clasificación → reintento → reanudación), no rendimiento.

| Prueba | Resultado medido |
| :--- | :--- |
| Tests del lab contra la solución / contra la plantilla | 60/60 OK · 55 fallos, todos `NotImplementedError` |
| Plataforma `LocalExecutor`: DDP 2 procesos (gloo), rank 1 sale con 75 en el paso 12 | clasificado como fallo de infraestructura → intento 2 reanuda en el paso 10 → `SUCCEEDED`; loss 6,716 → 0,547 (14,7 s) |
| `torchrun --max-restarts=1` con la misma caída | 1 reinicio, reanuda en el paso 10, loss final **idéntica** a la ejecución sin caída (40,8 s frente a 24,4 s) |
| Ray Train `TorchTrainer` (2 workers CPU, `FailureConfig(max_failures=1)`), excepción en la época 3 | reinicio desde el checkpoint de la época 3 y fin en la época 5 (56,5 s); con `max_failures=0`, falla el job |

**Limitaciones.** Windows: `torchrun` necesita forzar `use_libuv=False` en `TCPStore` (`training/torchrun_win.py`) y los reinicios
tardan más porque el rank superviviente queda bloqueado en el colectivo de gloo (`--pg-timeout`). Flyte y los manifiestos de
KubeRay/Kueue (`k8s/`) no se ejecutaron (necesitan un backend de Flyte y el clúster `kind` de B5.4, sin espacio en `C:`).

## 11. B3.1d — Precisión mixta en `Qwen3.5-4B` por `0,99 €` frente a `Ternary-Bonsai-2-4B` (`GTX 1050 2 GB`)

> Práctica completa, trayectoria de los 12 experimentos y receta campeona (`Exp 007`): [`b3_3_qwen35_4b_mix/README.md`](b3_3_qwen35_4b_mix/README.md) · **Informe técnico en Typst:** [`c3_b3_3_qwen35_4b_report.typ`](docs/pdf/sections/c3_b3_3_qwen35_4b_report.typ) ([web](https://campus.theunixroot.dev/docs/campus/curso3/b3-1d-qwen35-4b-mix-mtp-informe/) · [PDF](https://campus.theunixroot.dev/docs/pdf/Qwen35_4B_Mix_MTP_GTX1050_Report.pdf)) · **Hugging Face (`Apache-2.0`):** [`Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF`](https://huggingface.co/Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF). Datos completos: [`artifacts/b3_3_qwen35_4b_mix_results.json`](artifacts/b3_3_qwen35_4b_mix_results.json) y [`artifacts/b3_3_qwen35_4b_upload_verify.json`](artifacts/b3_3_qwen35_4b_upload_verify.json).

Partiendo de `Qwen3.5-4B-BF16.gguf` (`8023,65 MiB`), el bucle autónomo Worker-Auditor (`research_chatroom/orchestrator.py`, `12` experimentos, `36` llamadas API, **`0,9867 EUR`**) buscó la mejor receta mixta `--imatrix` + `--tensor-type` bajo restricciones reales en GTX 1050 (`-ngl 99 -c 2048` KV `f16`, `VRAM pico <= 1900 MiB`, `tg128 >= 18,0 tok/s`, `SameTop >= 60 %`). Comparativa homogénea sobre los mismos splits (`12×512` `dev` y `heldout`, `-ub 128`, logits `Qwen3.5-4B BF16`):

| Modelo | Método | GGUF (MiB) | PPL `dev` | `KLD dev` vs BF16 | `SameTop dev` | PPL `heldout` | `KLD heldout` | `tg128` (`tok/s`) | Prompts |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Qwen3.5-4B` Baseline | PTQ uniforme (`IQ2_XXS` + `Q3_K`) | `1310,83` | — | `0,6493` | `65,52 %` | — | `0,8541` | `18,76` | 3/3 |
| **`Qwen3.5-4B` Exp 007** | **PTQ mixto (`imatrix`, `0,99 €`)** | `1447,70` | **`15,7895`** | **`0,4382`** (`-32,5 %`) | `69,64 %` | **`9,7664`** | `0,6206` | `18,58` | **4/4** |
| **`Ternary-Bonsai-2-4B`** | QAT TPU + Hadamard `PQ2_0` (`bin-prism` stock) | **`1215,59`** | `20,0573` | `0,4697` | **`70,16 %`** | `10,3491` | **`0,5609`** | **`32,10`** *(52,5 MTP)* | **4/4** |

- **Veredicto:** sin QAT, proteger `attn_v`/`attn_output`/`ssm_out` (`Q4_K`) y las capas extremas de `ffn_down` (`0–6, 25–31` en `IQ3_XXS`) recorta un **`32,5 %` el KLD** (`1860 MiB` VRAM pico en `-c 2048`, `18,58 tok/s`), supera a `Ternary-Bonsai-2-4B` en perplejidad (`15,79` vs `20,06` dev; `9,77` vs `10,35` heldout) y en `KLD dev`, mientras `Bonsai-2-4B` mantiene la ventaja en tamaño (`-232 MiB`), velocidad (`1,73×` / `52,5 tok/s` MTP) y `KLD heldout` (`0,561` vs `0,621`).
- **Extensión MTP (`blk.32.*`, tronco `Exp 007` invariante con `KLD = 0,438178` / `PPL = 15,7895`):** partiendo de `unsloth/Qwen3.5-4B-MTP-GGUF`, una ablación controlada sobre `blk.32.*` (`Q4_K` `1512,4 MiB` → `Q3_K` `1497,2 MiB` → `Mixto Q4_K+Q2_K` `1491,4 MiB` → `Q2_K` `1485,5 MiB`) demuestra que proteger `blk.32.{nextn.eh_proj,attn_v,attn_output}=Q4_K` con el resto de `blk.32` en `Q2_K` cabe entero en `-c 2048 f16` sin *spill* PCIe (`1938–1946 MiB` VRAM, `130,8–135,1 tok/s` prefill) y sube el decode real en `llama-server` (`--spec-draft-n-max 2`) de `18,43` a **`21,72–21,85 tok/s`** (`+18 %`, `59,97 %` aceptación, `5/5` prompts); con KV `q4_0`, `blk.32=Q3_K` alcanza **`22,43 tok/s`** (`65,38 %` aceptación). Ambos GGUFs verificados están publicados en [`Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF`](https://huggingface.co/Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF).

## 12. B3.4 — Optimización de kernels CUDA `sm_61` `PQ2_0 + Q8_1 __dp4a` en `Ternary-Bonsai-2-4B`

### Fase 1: `ncols = 1` (`R = 2`, decode puro `tg128`)

> Datos archivados: [`artifacts/b3_4_pq2_dp4a_r2_results.json`](artifacts/b3_4_pq2_dp4a_r2_results.json). Bucle microbench `chatroom` (`15` experimentos, **`0,9007 EUR`**) seguido de integración en `PrismML-Eng/llama.cpp` (`43f31f4`, GTX 1050 `sm_61`, `-ngl 99 -fa on`).

| Variante (`Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0`) | `pp512` (`tok/s`) | `tg128` (`tok/s`) | `MTP decode` (`tok/s`) | Aceptación draft | VRAM pico (MiB) | `KLD ub512/ub3` |
| :--- | ---: | ---: | ---: | :---: | ---: | :---: |
| **PrismML stock (`43f31f4`)** | **301,64** | 32,10 | 52,46 | 70,9 % | **1897** | ref (`PPL 16,13`) |
| **Port Pascal ArtyomITA (`43f31f4+pascal`, `R=4`)** | 253,00 | 41,55 (`+29,4 %`) | 54,93 | 70,5 % | 1849 | `0,0 / -0,0` (`100 %`) |
| **Chatroom `dp4a` `R=2` (`43f31f4+pascal+chatroom_r2`)** | **301,09** | **49,25 (`+53,4 %`)** | **56,22** *(58,50 en arnés B3.4)* | 70,5 % | 1939 | `0,0 / -0,0` (`100 %`) |

- **Qué optimizó la Fase 1:** en el microbenchmark aislado sobre formas reales del 4B (`9216×2560`, `2560×9216`, `2560×4096`, `4097×2560`), bajar de `R = 4` (`434,01 GFLOP/s`) a **`R = 2`** filas por warp (`514,71 GFLOP/s`, `+18,6 %`, `max_abs_err = 0,0`) redujo la presión de registros en los 5 SMs de GP107 y llevó `tg128` (`ncols = 1`) de `32,10 → 49,25 tok/s` (`+53,4 %`), manteniendo paridad exacta (`KLD = 0,0`, `SameTop = 100 %`) y `pp512 = 301,09 tok/s`.

### Fase 2: `ncols = 2, 3, 4` (verificación especulativa MTP)

> Práctica y explicación física completa: [`b3_4_pq2_mtp_ncols24/README.md`](b3_4_pq2_mtp_ncols24/README.md) · **Fork `llama.cpp` compilable (`sm_61`):** [`TheUnixRoot/llama.cpp` (`prism` @ `14bb12d`)](https://github.com/TheUnixRoot/llama.cpp/tree/prism). Datos archivados: [`artifacts/b3_4_pq2_mtp_results.json`](artifacts/b3_4_pq2_mtp_results.json). Bucle `research_chatroom` Worker–Auditor (`0,9524 EUR`, `34` llamadas API, commit campeón `0d5952a`, gate completo en GTX 1050 `sm_61` tras enfriamiento térmico `<= 62 °C`).

| Variante (`b3_4_pq2_mtp_ncols24`) | `MTP dev` (`tok/s`) | `MTP heldout` (`tok/s`) | Microbench `c2 / c3 / c4` (`GFLOP/s`) | Registros `ptxas` (`c2/c3/c4`, spills) | `tg128` / `pp512` (`tok/s`) | `KLD ub1..ub512` (máx.) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **Baseline (`8c824ae`, bucle `w=0..3` + `v[R][C]`)** | 58,50 *(74,19 %)* | 53,94 *(61,50 %)* | `641,5 / 1082,0 / 1021,6` | `96 / 128 / 128` (`0`) | `49,25 / 299,55` | `1,98e-4` (`99,22 %`) |
| **Campeón (`0d5952a`, bucle único `c += 32`, `s[R][C]`)** | **67,82 (`+15,9 %`)** *(75,36 %)* | **62,87 (`+16,6 %`)** *(62,26 %)* | **`762,2 / 1357,5 / 1407,1`** (`+18,8/+25,5/+37,7 %`) | **`64 / 95 / 96`** (`0`) | `49,29 / 299,42` | `2,18e-4` (`>= 99,12 %`) |

- **Veredicto:** eliminar el bucle externo `w = 0..3` y los acumuladores duplicados `v[R][C]` redujo el uso de registros en `ncols = 2..4` de `96/128/128` a **`64/95/96` (`0 spills`)**, disparando el throughput del kernel hasta **`+37,7 %`** (`1407 GFLOP/s` en `ncols = 4`) y acelerando el decode especulativo MTP real en **`+16,6 %` en `heldout`** (`53,94 → 62,87 tok/s` con tasa de aceptación estable `61,50 → 62,26 %`) y **`+15,9 %` en `dev`** (`58,50 → 67,82 tok/s`; `+29,3 %` frente al `52,46 tok/s` stock de PrismML), sin degradar `tg128` (`49,29 tok/s`) ni `pp512` (`299,42 tok/s`). En contraste, bajar `R` a `2` (`-18,9 %`) destruyó la reutilización de activaciones y forzar `__launch_bounds__(128, 8)` provocó `15.340 B` de spills (`-62,8 %`).

## 13. Cirugía `Qwen4-9B` (`b3_4_qwen4_9b_surgery`): zero-training v1 → v2 (cerrado, 0 €) y healing Nivel 1 → v3 (≈ 4,6 €)

> Práctica, método y reproducción: [`b3_4_qwen4_9b_surgery/README.md`](b3_4_qwen4_9b_surgery/README.md) (§7) · Model card: [`MODEL_CARD_HF.md`](b3_4_qwen4_9b_surgery/MODEL_CARD_HF.md). Datos: [`decision_v2.json`](b3_4_qwen4_9b_surgery/artifacts/decision_v2.json), [`e2_v2.json`](b3_4_qwen4_9b_surgery/artifacts/e2_v2.json), [`final_verdict_v2.json`](b3_4_qwen4_9b_surgery/artifacts/final_verdict_v2.json), [`exp1_ple_variants.json`](b3_4_qwen4_9b_surgery/artifacts/exp1_ple_variants.json), [`exp1b_norm_variants.json`](b3_4_qwen4_9b_surgery/artifacts/exp1b_norm_variants.json). Gasto total de la cadena v2: **0,00 EUR** (CPU local; sin llamadas a Sonnet ni GPU en cloud).

Se convierte `Qwen4-35B-A3B` (256 expertos/capa) en un modelo de **9,0 B de parámetros** (48 expertos/capa, tabla PLE compacta) **sin ningún paso de gradiente**. Evaluación: arnés fp32 capa a capa en CPU, 16 trozos held-out de 256 tokens (8 base + 8 EN extra) deduplicados por 8-gramas; teacher = 35B BF16 con PLE exacto.

| Modelo | PPL base8 | × teacher | PPL all16 | EN | ES | código | `<think>` | Q4_K_M: aciertos / bucles |
| :-- | --: | --: | --: | --: | --: | --: | --: | :--: |
| Teacher `Qwen4-35B-A3B` | 6,92 | 1,0× | 7,45 | 12,7 | 11,6 | 3,36 | 4,64 | — |
| v1 (masa softmax, corpus antiguo) | 35,45 | 5,1× | 63,12 | 153,6 | 31,3 | 17,4 | 18,9 | 4/12 · 6 |
| **v2 (REAP-total, corpus v2)** | **20,77** | **3,0×** | **34,15** | 74,8 | 32,7 | 14,1 | **5,38 (1,16×)** | **6/12 · 4** |
| v2 con PLE exacto del teacher *(diagnóstico, no es un checkpoint)* | 15,73 | 2,27× | 25,53 | 54,5 | 26,8 | 8,33 | 5,04 | — |
| *(referencia)* preview de terceros IQ1_S | — | — | — | — | — | — | — | 7/12 · 5 |

- **Veredicto: `COHERENT: false`.** Puerta de PPL (≤ 2,5× → base8 ≤ 17,30): 20,77 ✗; batería ≥ 7/12: 6 ✗; bucles ≤ 2: 4 ✗. Q4_K_M de v2: `5,232 GiB`, puerta de normas `154/154 PASS`.
- **Qué mejoró (−46 % de PPL all16 frente a v1):** criterio REAP-total (Σ g·‖f‖₂) sobre un corpus natural multi-dominio (router: 192 × 512 tokens; PLE: 4,01 M tokens). La retención de activaciones top-8 del teacher **no** predijo el PPL: C1 (conteo top-8) retiene más (35,1 % frente a 31,7 %) y rinde peor (27,16 frente a 20,77). Con PLE compacto → exacto: v1 35,45 → 27,67; C1 27,16 → 20,92; **C3b 20,77 → 15,73**; C0 47,11 → 38,46; C4b 43,06 → 35,19.
- **El PLE compacto cuesta ≈ 25 %** (20,77 → 15,73). `<think>` queda casi recuperado y **EN es el dominio más débil** (5,9× en base8, 7,0× en las 8 piezas extra).

### Experimentos 1 y 1b: vector por slot del PLE

Un barrido de los 128 shards del PLE del teacher (41 GB, ~2 h) acumuló por slot de la tabla compacta (≈ 26 filas del teacher colisionan en cada uno) los estadísticos `Σ cᵢvᵢ`, `Σ cᵢ²vᵢ`, `Σ cᵢ`, `Σ cᵢ²`, `max cᵢ` y el vector top-1, para evaluar variantes cerradas del vector del slot **sin tocar el checkpoint** (`make_v2p.py` no se ejecutó).

| Variante (PPL base8; v2 = 20,77) | Sin restaurar norma | Con norma restaurada a ‖top-1‖ |
| :-- | --: | --: |
| Top-1 enviado (V0) | **20,77** | — |
| A · media ponderada por conteo | 22,61 | 21,65 (0,85×: 21,85) |
| B · encogimiento hacia la media de la cabeza (λ = 32) | 24,39 | 24,43 |
| C · media afilada (pesos c²) | 20,76 | **20,57** |
| D · *gating* τ = 0,5 con media | 22,20 | 21,65 |
| B · encogimiento hacia 0 (λ = 8 / 32 / 128 / 512) | 22,74 / 23,27 / 25,45 / 33,02 | — |
| D · *gating* con cero (τ = 0,3 / 0,5 / 0,7) | 24,80 / 33,37 / 50,80 | — |

- **Ninguna variante mejora el top-1** (mejor: 20,57, −1 %, dentro del ruido: dos tablas top-1 con corpus distintos ya difieren un 0,6 %). El umbral para construir `v2p` era base8 < 19,5; no se construyó.
- **El coseno con el vector exacto mejora (0,306 → 0,356) y el PPL empeora**: la rama `value` del PLE es lineal en el embedding, y a igual coseno el PPL sube de forma monótona al caer la norma (familia B: norma 0,44 → 0,14 da 22,7 → 33,0).
- **Matiz sobre la norma:** restaurarla recupera aproximadamente la mitad de la pérdida de las variantes de media (A: 22,61 → 21,65; D: 22,20 → 21,65), pero **no** las lleva por debajo del top-1 (siguen un 4 % por encima) y no ayuda a B (24,39 → 24,43). El encogimiento de norma no explica que las alternativas no superen al top-1.
- **Conclusión:** entre los vectores de slot en forma cerrada, el top-1 ya roza el techo zero-training para una tabla que reparte cada slot entre ~26 filas. El 25 % restante hasta el PLE exacto necesita una tabla entrenada.

### Healing Nivel 1: v3 (1× H100, ≈ 4,6 €)

> Detalle, curva y reproducción: [`b3_4_qwen4_9b_surgery/README.md` §8](b3_4_qwen4_9b_surgery/README.md#8-v3-healing-nivel-1-done) · diseño: [`infra/scaleway-train/HEALING_N1_DESIGN.md`](infra/scaleway-train/HEALING_N1_DESIGN.md). Datos: [`final_verdict_v3.json`](b3_4_qwen4_9b_surgery/artifacts/final_verdict_v3.json), [`eval_v3_bf16.json`](b3_4_qwen4_9b_surgery/artifacts/eval_v3_bf16.json), [`eval_ood_v2_v3.json`](b3_4_qwen4_9b_surgery/artifacts/eval_ood_v2_v3.json), [`battery_v3_q4km.json`](b3_4_qwen4_9b_surgery/artifacts/battery_v3_q4km.json), [`instruct_sanity_v3_q4km.json`](b3_4_qwen4_9b_surgery/artifacts/instruct_sanity_v3_q4km.json).

Sobre la semilla v2 se entrenaron **712 M parámetros (7,9 %)**: tabla PLE, proyecciones/normas PLE, routers, hyper-connections, normas y LoRA de rango 16 en atención, DeltaNet, expertos compartidos y los 48 expertos (fusionado en BF16). LR por grupos (tabla PLE `1e-3`, LoRA `2e-4`, resto `1e-5…3e-5`), pesos maestros fp32, CE por trozos; corpus de **23,9 M tokens** abiertos deduplicados contra el held-out (EN 35 / ES 20 / código 20 / `<think>` 20 / chat 5 %). Una H100 (`fr-par-2`), `2.620 tok/s` (≈ 6 % de MFU): **200 pasos = 13,1 M tokens en 84 min**; la regla de éxito paró el entrenamiento. El primer intento falló a los 154 s (≈ 0,15 €) por los kernels del Hub con `HF_HUB_OFFLINE=1`; arreglado con `USE_HUB_KERNELS=NO`.

| Evaluación local fp32 (CPU) | Teacher | v1 | v2 | **v3** |
| :-- | --: | --: | --: | --: |
| PPL base8 | 6,92 | 35,45 | 20,77 | **10,30** (1,49×) |
| PPL all16 | 7,45 | 63,12 | 34,15 | **16,13** (2,17×) |
| EN · ES · código · `<think>` | 12,7 · 11,6 · 3,36 · 4,64 | 153,6 · 31,3 · 17,4 · 18,9 | 74,8 · 32,7 · 14,1 · 5,38 | 37,3 · 18,4 · 7,52 · **2,18** |
| Q4_K_M, batería de 12: aciertos / bucles | — | 4/12 · 6 | 6/12 · 4 | **10/12 · 0** |
| PPL fuera de distribución (24 chunks) | — | — | 32,97 | **14,58** (0,44×) |

- **Veredicto: `COHERENT: true`** (PPL base8 ≤ 17,30, batería ≥ 7/12, bucles ≤ 2, puerta de normas 154/154). El checkpoint fusionado reproduce el modelo con LoRA activo (10,299 frente a 10,32 del proxy en GPU). Q4_K_M de v3: `5,232 GiB`. Fallos de la batería: `chem` (oro → «G») y `widgets` (100 min en vez de 5).
- **Fuera de distribución** (WikiText-2 test con artículos distintos de los del held-out, Wikipedia ES general y stdlib de CPython; 0 ventanas de 32 tokens compartidas con `data_heal/`): v3/v2 = **0,39** EN · **0,40** ES · **0,55** código · **0,44** en conjunto. No hay referencia del teacher para este split.
- **Sanidad instruct** (5 prompts fuera de la batería, voraz): **4/5 correctos**, todas las respuestas concisas y **directas (ninguno de los 5 prompts cortos produjo bloque de razonamiento)** en los 3 modos probados; con prompts que piden razonar paso a paso sí se abre un bloque `[Start thinking]` y 2 de 3 seguían abiertos al tope de 768 tokens (razonamiento coherente, no probado más allá); falla «¿Quién escribió Don Quijote?» («William Quixote», alucinación).
- **Reservas.** (1) `<think>` en **2,18 frente a 4,64 del teacher**: un modelo podado no debería superar al 35B; apunta a adaptación a OpenR1 y a su plantilla de chat (idéntica en todo el corpus y en los chunks held-out), no a mejor razonamiento. (2) Los 16 chunks de la puerta comparten *distribución de fuentes* con el corpus (sin pasajes copiados); el split OOD es la comprobación independiente y coincide en sentido y magnitud, aunque es pequeño (24 chunks). (3) EN sigue en 2,9–3,2× el teacher y la memoria factual es poco fiable.
- **Coste y cierre:** ≈ **4,6 €** de H100 (92 min de instancia + 3 min del intento fallido; tarifa del catálogo × minutos medidos). Scaleway queda a cero: cómputo destruido con 0 servidores / 0 volúmenes / 0 IPs verificado por API, y bucket, proyecto e IAM purgados.

### Benchmarks públicos estándar en BF16 (`b3_4_qwen4_9b_surgery/bench/`)

Evaluación en BF16 nativo (`Theunixroot/Qwen4-9B-A3B`, commit `bc7fad8d…`) en local (`GTX 1050 2 GB`, streaming capa a capa `--backend layer_stream`, 0 €) y en cloud (`Scaleway L40S-1-48G`, `vLLM 0.35.0`, `Qwen4ExpForCausalLM`, infra en [`infra/scaleway-bench/`](infra/scaleway-bench/README.md)):

| Benchmark | Entorno y configuración | Métrica | `Qwen4-9B-A3B` (BF16) | `Qwen4-35B-A3B` (Oficial) |
| :--- | :--- | :--- | ---: | ---: |
| `gpqa_diamond_zeroshot` (198) | 0-shot MC, `GTX 1050` `layer_stream` (`1,19 GiB` pico, `2.629 s`, 0 €) | `acc_norm` | **29,29 % ± 3,24 %** (`58/198`) | 86,9 % (CoT) |
| `gpqa_diamond_cot_zeroshot` (198) | 0-shot CoT (*thinking* `high`, `temp=1.0`, `top_p=0.95`, `top_k=20`, `32K`), `L40S` `vLLM` (`1.816 s`, hasta `1.109 tok/s`) | `lm-eval` `flexible-extract` | **21,21 % ± 2,91 %** (`42/198`) | **86,9 %** |
| `gpqa_diamond_cot_zeroshot` (198) | Auditoría offline sobre las mismas salidas rescatando `\boxed{X}` / `(X)` | Exact Match rescatado | **28,28 %** (`56/198`) | **86,9 %** |
| `wikitext` (62) | 0-shot, `L40S` `vLLM` (`97,8 s`, tanda `qwen4_l40s_vllm`) | `word_perplexity` | **24,38** (`24,377`) | — |
| `arc_challenge` (1.172) | 25-shot, `L40S` `vLLM` (`430,1 s`, tanda `qwen4_l40s_vllm`) | `acc_norm` | **45,05 % ± 1,45 %** (`40,36 %` `acc`) | — |

- **Lectura metodológica y de formato:** `lm-eval` (`0.4.13`) registró `0,00 %` en `strict-match` y descartó `52/198` salidas como `[invalid]` en `flexible-extract` porque el modelo responde habitualmente con `\boxed{X}` (`147/198` casos) en lugar de `(X)`. Al rescatar el formato (`gpqa_cot_format_audit.json`), sube al **28,28 %** (`56/198`; `5/198` bucles de caracteres y `11/198` sin letra), prácticamente alineado con el `29,29 %` de *loglikelihood* (azar = `25 %`) frente al **86,9 %** oficial del 35B: recuperar la perplejidad del lenguaje con 13,1 M de tokens **no** conserva el razonamiento científico tras podar 208/256 expertos. Además, en `vLLM 0.35.0` sobre híbridos `GDN + QSA`, el bloque de KV se alinea a `1.088` tokens (`kv lcm block sizes 1088`), anulando el *prefix caching* en *few-shot* cortos (`hellaswag` ~832 tok/prompt) pero alcanzando `1.109 output tok/s` en generación continua CoT (`64` secuencias). Coste L40S acumulado (~51 min abortados en `hellaswag` + ~34 min `gpqa_diamond_cot_zeroshot`): ~2,1 €; Scaleway destruido a **0/0/0** por API. Artefactos: [`model_card_benchmarks.md`](b3_4_qwen4_9b_surgery/bench/artifacts/model_card_benchmarks.md) y [`gpqa_cot_format_audit.json`](b3_4_qwen4_9b_surgery/bench/artifacts/gpqa_cot_format_audit.json).

### Estado y siguiente paso

- **Línea zero-training cerrada** (v1, v2: no coherentes). `out/Qwen4-9B-v2-BF16` (16,79 GiB) queda **intacto y en solo lectura** (idéntico a su manifiesto SHA-256, `artifacts/v2_manifest.json`); v1 también.
- **v3 empezó como checkpoint de investigación local; después se publicó en HF** (`Theunixroot/Qwen4-9B-A3B`, ver [§8.8 de B3.4b](b3_4_qwen4_9b_surgery/README.md)). Conservados: `out/Qwen4-9B-v3-BF16`, `out/gguf/Qwen4-9B-v3-Q4_K_M.gguf` y el estado entrenado (`heal_state_last.safetensors`, 1,42 GB, SHA-256 `d2f1f613…`).
- Siguiente práctica: `Qwen3.5-2B` (`N3A-1` KL-QAT).

## 14. `Qwen3.5-2B N3A-1` → KL-QAT (Fase 1): paridad de la línea base y datos verificados (0 €, sin entrenar)

Mediciones reales de la preparación (`artifacts/b3_1_klqat_prep/`, detalle en [`b3_1_hadamard_bonsai/README.md` §4.5](b3_1_hadamard_bonsai/README.md)):

| `N3A-1 PQ2_0` | Archivado | Regenerado |
| :-- | --: | --: |
| Tamaño | 493,3 MiB | 493,3 MiB |
| PPL (WikiText-2, 8×512) | 53,1229 | 53,1229 |
| KLD medio / SameTop | 1,377626 / 47,059 % | 1,377635 / 47,059 % |
| Fuga `F16 → PQ2_0` | — | 0,020 PPL (límite 0,15) |
| Duelo de 10 prompts | 0/10 vacíos | 0/10 vacíos, 10/10 idénticos |
| `tg128` | 70,37 tok/s | 21,7 tok/s (GPU en P5 a 696/810 MHz; no es calidad) |

`DATA/` del KL-QAT: 27,99 M tokens (4 dominios), tokens especiales de Qwen3.5 presentes, 0 contaminación de 32-gramas con held-out y OOD tras eliminar 6 filas de código; la política de 8-gramas del chat no se cumple (≈ 34 %, conservadora). **Resultados del KL-QAT (H100 de Scaleway, 2026-12-07):** Gate 0 con `fla` real superado; 4.464 tok/s y 26,8 GiB de pico; la corrida paró en el paso 300/427 por la regla `success` (cosine decay a medias). Con el mismo arnés y la GPU en P0:

| `PQ2_0` 493,3 MiB (WikiText-2, 8×512) | PPL | KLD medio | SameTop | `tg128` (GPU en P0) | Duelo: vacías / con bucle |
| :-- | --: | --: | --: | --: | --: |
| `N3A-1` PTQ (línea base) | 53,12 | 1,378 | 47,06 % | 59,9 tok/s | 0/10 · 7/10 |
| **`N3A-1` + KL-QAT (paso 300/427)** | **27,78** (±2,0) | **0,781** | **58,82 %** | 59,9 tok/s | 0/10 · **1/10** |
| `Ternary-Bonsai-2-2B` | 25,48 | 0,524 | 64,46 % | 59,7 tok/s | 0/10 · 0/10 |

Fuga F16 → `PQ2_0` 0,014 PPL; round-trip del exportador sin entrenar idéntico byte a byte al `PQ2_0` de la línea base. Coste ≈ 4,0 € (Tanda 1) + ≈ 0,8 € (Tanda 0). Con **32 chunks** (±0,8 de error; los 8 primeros chunks eran más difíciles): `N3A-1` PTQ 40,59 · **KL-QAT paso 300 23,23** · Bonsai 20,11 de PPL, y KLD 1,294 · 0,786 · 0,521: el hueco con Bonsai es real (+3,1 PPL, +15 %). No se ha corrido ningún benchmark estándar. Detalle y reservas en [`b3_1_hadamard_bonsai/README.md` §4.5](b3_1_hadamard_bonsai/README.md).


**Referencia F16 del 2B a 32 chunks:** PPL **10,6489** (datos: [`artifacts/b3_1_klqat_prep/baseline_f16_c32.json`](artifacts/b3_1_klqat_prep/baseline_f16_c32.json)); es la referencia del KLD/SameTop de todas las filas de 32 chunks de esta sección. Con 32 chunks, `N3A-1` PTQ: PPL 40,59 · KLD 1,294 · SameTop **50,88 %** ([`eval_n3a1_ptq_c32.json`](artifacts/b3_1_klqat_prep/tanda1_h100/eval_n3a1_ptq_c32.json)).

**Tanda 2 (427 pasos completos, ≈ 5,5 €, `rule: completed`, 6.716 s):** con 32 chunks de WikiText-2 el resultado es **PPL 23,2298 / KLD 0,783 / SameTop 61,26 %**, prácticamente igual al del paso 300 de la Tanda 1 (23,2306 / 0,786 / 61,10 %); los 127 pasos extra no mejoraron la métrica y el hueco con `Ternary-Bonsai-2-2B` (20,11 / 0,521 / 66,80 %) sigue abierto. Exportación de cero fuga (151 tensores, `max_abs_roundtrip_diff = 0`), `PQ2_0` de 493,3 MiB, 59,8 tok/s, duelo 0/10 vacías. Datos en `artifacts/b3_1_klqat_prep/tanda2_h100/`.

## 15. `Qwen3.5-4B N3A-1` (Fase A del programa offline, 0 €): PTQ frente a `Ternary-Bonsai-2-4B`

Preparación y medición locales (`GTX 1050 2 GB`, GPU en P0, binario `43f31f4`, 32 chunks de WikiText-2 ctx 512; datos en `artifacts/b3_1_qwen35_4b_n3a1/`).

| `PQ2_0` | Tamaño | PPL | KLD medio | SameTop | `tg128` | Duelo (vacías) |
| :-- | --: | --: | --: | --: | --: | --: |
| `Qwen3.5-4B` referencia (Q8_0, ver abajo) | 4,2 GiB | 8,15 | 0 | 100 % | — | — |
| `N3A-1` PTQ (GPTQ ternario con Hadamard 512) | 1.093,4 MiB | 32,73 | 1,436 | 51,74 % | 27,9 tok/s | 0/10 |
| `Ternary-Bonsai-2-4B` | 1.215,6 MiB | 14,45 | 0,506 | 71,50 % | 27,7 tok/s | 0/10 |

- **Misma conclusión que en el 2B:** el PTQ ternario puro se queda en KLD ≈ 1,4 (en el 2B, 1,29-1,38) y el hueco con Bonsai (KLD 0,51) solo lo cierra el post-entrenamiento. Aquí el PTQ del 4B es incluso algo peor en KLD que el del 2B.
- **Referencia en Q8_0, no F16:** por precaución con los 7,7 GiB de RAM de Docker/WSL2 (el F16 del 4B pesa 8,4 GiB) el KLD/SameTop se miden contra los logits de un `Q8_0` (4,2 GiB, 8,51 bpw). **No se probó** con el F16 (en `b3_2` el F16 de 8,6 GiB de Gemma sí se midió en ese mismo Docker, así que probablemente habría funcionado, más lento). La PPL absoluta y el KLD frente a F16 pueden diferir ligeramente; es una desviación documentada, no un resultado oculto.
- **Orden de cabezas V:** `tiled` (PPL de PyTorch 10,0297 frente a 10,0252 de llama.cpp en 8 chunks; `grouped` da 304,76).
- **VRAM a `-c 2048`** (`llama-cli`, `-ngl 99`, `-fa on`): pico **1.345 MiB** con `-ub 512` y KV f16; 1.285 MiB con `-ub 128`; 1.257 MiB con KV `q8_0` y `-ub 128`. Dentro del límite de 1,90 GiB (la estimación analítica de 2,01 GiB era conservadora).
- **Corrección de código descubierta por el 4B:** el ancho de entrada de `ssm_out`/`attn_output` es 4.096 en el 4B y 2.560 su `n_embd`; en el 2B coinciden (2.048), y por eso el pipeline N3A asumía `n_embd`. Parcheado en `gptq_ternary.py`.
- **Coste de cómputo:** GPTQ N3A-1 del 4B 3,4 h (12.373 s) en la `GTX 1050`; 0 € de pago.
- **Pendiente (requiere H100, OK explícito):** KL-QAT del 4B. El estimador analítico da 84 GiB a `micro_rows 4`, por encima de 80: el pico real hay que medirlo en la Tanda 0 (ver `infra/scaleway-train/LECCIONES_GPU_DE_PAGO.md`). El *round-trip* del exportador en pesos reales del 4B no se puede hacer offline (necesita ~17 GiB de RAM de host).

---

## 16. B3.8 — Poda de expertos de `Gemma 4 26B-A4B` (`moe_gemma4`): cerrado tras Tanda 0 y diagnóstico offline (`2026-12-09/10`)

> Documentación completa, cifras y análisis de cierre: [`b3_8_gemma4_26b_moe_prune/README.md`](b3_8_gemma4_26b_moe_prune/README.md) · Anatomía: [`PRUNING_BLUEPRINT.md`](b3_8_gemma4_26b_moe_prune/PRUNING_BLUEPRINT.md) · Artefactos Tanda 0: [`b3_8_gemma4_26b_moe_prune/artifacts/tanda0/summary.json`](b3_8_gemma4_26b_moe_prune/artifacts/tanda0/summary.json) · Validación API (**REJECT**): [`20261209_213638_moe_t0_teacher_anomaly.json`](research_chatroom/room_state/validations/20261209_213638_moe_t0_teacher_anomaly.json).

**Objetivo.** Podar estructuralmente los expertos de `google/gemma-4-26B-A4B-it` (`128` expertos/capa, top-8, `25,23 B` texto) a **A (`37` expertos, `8,99 B`, `16,76 GiB` BF16)** y **B (`24` expertos, `6,67 B`, `12,44 GiB` BF16)**, curar con KL-healing y comparar contra los `Q4_0` oficiales de Gemma 4 y `Qwen4-9B v3`.

### Líneas base medidas (`llama.cpp b13098`, CPU, contenedor `--network none`)

Protocolo: `ctx=512`, `b=128`, `32` chunks `wiki.test.raw` + `20` chunks mezcla multilingüe held-out ([`baselines_table.md`](b3_8_gemma4_26b_moe_prune/artifacts/baselines_table.md)):

| Modelo | Cuantización | GiB | `wiki` PPL | `wiki` bpb | `mix` PPL | `mix` bpb |
| :--- | :--- | --: | --: | --: | --: | --: |
| Gemma 4 E2B oficial | `Q4_0` (QAT) | 3,12 | 40,92 ± 1,81 | 1,225 | 28,31 ± 1,65 | 1,163 |
| Gemma 4 E4B oficial | `Q4_0` (QAT) | 4,80 | 27,08 ± 1,13 | 1,089 | 20,54 ± 1,16 | 1,051 |
| Qwen4-9B-A3B v3 (nuestro) | `Q4_K_M` | 5,23 | 17,32 ± 0,56 | 0,947 | 16,87 ± 0,76 | 0,946 |

### Tanda 0 (`moe_gemma4_t0`, 1× `H100-1-80G` `fr-par-2`, 31 min, `rc=0` operativo) y verificación `llama.cpp`

- **Rendimiento medido de healing (`K=37`, `rows_per_step=16`):** `micro_rows=1` → `550,0 tok/s` (`22,12 GiB`) · `micro_rows=2` → `817,9 tok/s` (`22,53 GiB`) · **`micro_rows=4` → `1.141,7 tok/s`, pico `25,31 GiB` VRAM** ([`plan_t1.json`](b3_8_gemma4_26b_moe_prune/artifacts/tanda0/plan_t1.json)).
- **Anomalía en H100 (`bpb_eval.json`, `mask_eval.json`):** el profesor 26B sin podar midió **PPL `9.686,2` (`bpb 3,029`)** en `wiki` y **`1.675,2` (`bpb 2,586`)** en `mix` (esperado sano: ~15–30), `teacher_self_kl = 0,0367` nats, y planes podados al 75–81 % puntuaron mejor que el profesor (`reap_24` `3.296,1`, `reap_64` `4.311,0`). Veredicto API: **REJECT** (`0,1844 EUR`).
- **Verificación independiente de `K37` a 0 EUR (`llama.cpp b13098`, CPU):** convertido `K37/pruned` a `Q4_0` (`4,91 GiB`), midió **`wiki` PPL `26.226,50 ± 2.241,52` (`bpb 3,358`)** en 32 chunks y **`mix` PPL `14.485,31 ± 1.624,06` (`bpb 3,333`)** en 20 chunks ([`ppl_gemma4_26b_pruned_k37_unhealed_q4_0.json`](b3_8_gemma4_26b_moe_prune/artifacts/ppl_gemma4_26b_pruned_k37_unhealed_q4_0.json); comprobación adicional de 4 chunks `wiki`: `31.486,18 ± 8.222,09` en [`ppl_k37_pruned_q4_0_c4.json`](b3_8_gemma4_26b_moe_prune/artifacts/ppl_k37_pruned_q4_0_c4.json)), coincidiendo en orden de magnitud con el **`21.690`** del arnés en H100.
- **Estadísticas de routing (`expert_stats.json`, 256 filas `eager`):** `count` en `K=37` retuvo una media de **63,57 %** de activaciones por capa; `reap = act/count` retuvo solo **28,82 %** (equivalente a aleatorio `37/128`) al premiar expertos raramente activados.
- **Por qué se abandona aquí:** tras la doble señal negativa (profesor roto en H100 cuya causa raíz queda sin aislar al no gastar GPU en `moe_gemma4_diag`, y `K37` verificado con PPL `26.226` en `wiki` y `14.485` en `mix` en `llama.cpp` frente a `E4B Q4_0` = `27,08` / `20,54` y `Qwen4-9B v3` = `17,32` / `16,87`), continuar requeriría diagnóstico en H100 + corrección (`REAP-total` y validación previa del profesor) + repetir Tanda 0 + pagar ~8–10 EUR de Tanda 1 sin garantía de competitividad. Cómputo de Scaleway destruido (`0/0/0` verificado por API).

---

## 17. `B3.5` (Opción A `NO GO`) vs. `B3.6` (Opción B Ganadora: `Qwen/Qwen3.5-4B` Multi-LoRA en `1× L4`)

> Documentación detallada: [`b3_5_qwen4_ladder/README.md`](b3_5_qwen4_ladder/README.md) · [`b3_5_qwen4_ladder/artifacts/OVERNIGHT_OPTION_A_REPORT.md`](b3_5_qwen4_ladder/artifacts/OVERNIGHT_OPTION_A_REPORT.md) · [`b3_6_micro_llm_distill/README.md`](b3_6_micro_llm_distill/README.md) · [`STAGE3_FINAL_VERDICT.md`](b3_6_micro_llm_distill/STAGE3_FINAL_VERDICT.md).

Tras cerrar Opción A (`Qwen4-35B-A3B → 20B K=144 [1b]`: **`macro_qa = 34,319 %`**, **`0,00 %` en `HumanEval`/`MBPP`**, cirugía `V2` `NO GO` a `KL_cod = 0,31688` y `V3` HC-SMoE con **`0/40` capas fusionables** [`max_cos` mediano **`0,0689`**]; gasto Modal cerrado en **`$2,85`**), se ejecutó **Opción B (`Qwen/Qwen3.5-4B` FP8 + Multi-LoRA `r=32`, `attn+GDN+MLP`, en `1× NVIDIA L4`)**:

| Sistema (`2.195` ítems `gen_pack.jsonl`) | `macro_qa` (`6` suites) | `macro_qa` (`7` suites) | `FinQA` (`300`) | `HumanEval` (`164`) | `MBPP` (`257`) | `MedMCQA` (`400`) | `HeadQA ES` (`400`) | `MMLU-ProX ES` (`400`) | `benchmark_v2` (`226`) | Servido / HW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Qwen4-35B-A3B [0]`** *(techo)* | **`68,650 %`** | **`69,588 %`** | `46,67 %` | **`92,07 %`** | **`83,66 %`** | `56,75 %` | **`83,25 %`** | **`49,50 %`** | **`75,22 %`** | `H200` FP8 (`$4,99/h`) |
| `Qwen4-20B K=144 [1b]` *(Opción A)* | `34,319 %` | *—* | `28,67 %` | `0,00 %` | `0,00 %` | `56,00 %` | `73,75 %` | `47,50 %` | *—* | `L40S` (`$1,99/h`) |
| `Qwen3.5-4B` virgen (`B-virgin`) | `58,156 %` | `55,474 %` | `15,33 %` | `84,15 %` | `71,21 %` | `59,25 %` | `78,50 %` | `40,50 %` | `39,38 %` | `L4` FP8 (`758,8 tok/s`) |
| **`B1` Producción (`2/8` LoRAs + `base`)** | **`66,452 %`** | *pend. (`96/736`)* | **`55,00 %`** | `84,76 %` | `71,21 %` | **`59,75 %`** | `79,00 %` | **`49,00 %`** | *`NUT` → `base`* | **`1× L4` (`$0,74/h`, `--max-loras 4`)** |

- **Gate `benchmark_v2` (Workers AI `@cf/openai/gpt-oss-120b`):** completados `640/736` juicios antes de la cuota diaria gratuita (`429 code 4006`), cubriendo `100 %` de `gen_0` (`226/226`), `b_virgin` (`226/226`) y `28/28` de `NUTRICION` en `b1_domain_v2`: `lora_nutricion` rindió **`35,71 %` estricto (`10/28`) vs `39,29 %` (`11/28`) de `B-virgin`** (`-3,57 pp`; `core 63,69 %` vs `68,15 %`), activando el **downgrade a `base`** (`2/8` LoRAs activos: `lora_finanzas_sft` y `lora_ciencia`).
- **Comparativa `Sequence-SFT` vs `Top-64 KL` alineado:** corregir el `sys_prompt` en extracción de logits (`fin_sys_aligned.pt`) llevó a `lora_finanzas_kl_aligned` a `54,67 %` en `FinQA`, pero `lora_finanzas_sft` mantuvo ventaja global (`54,44 %` vs `53,97 %` en `FINANZAS`) y menos caída OOD en `HumanEval` (`81,71 %` vs `76,22 %`).
- **Producción (`topology-moe-gateway` + `qwen4-vllm` Modal):** `12,69 GiB` KV libres (`218.453` tokens) con `--max-loras 4`; `esc:esc-es-05` pasa a **`rep_4 = 0,0000`**; GPU Memory Snapshot restaura el servidor completo en `20,54 s` medios de sonda (`1,12 s` server-side; `$0,0042`/despertar) y **`14,21 s` TTFT en el *smoke test* final en frío** (`waking_gpu 130 ms`, failover `4 ms`, [`prod_smoke_b1.json`](b3_6_micro_llm_distill/artifacts/prod_smoke_b1.json)). Gasto acumulado final de diciembre: **`$2,85` (Opción A) + `$8,18` (Opción B + deploy) = `$11,03`** (bajo el límite Starter de `$28,00`). Ver [`b3_6_micro_llm_distill/README.md`](b3_6_micro_llm_distill/README.md).

---

## 18. Cierre definitivo de atención lineal en `Qwen3-0.6B-Base`: Power Retention vs. Gated DeltaNet vs. Gated DeltaProduct (`n_h = 2`)

> Informe técnico completo en Typst: [`c3_power_retention_fase1.typ`](docs/pdf/sections/c3_power_retention_fase1.typ) ([web](https://campus.theunixroot.dev/docs/campus/curso3/power-retention-vs-gdn-fase1-informe/)) · Artefactos consolidados (220 KB, sin pesos): [`artifacts/power_retention_gdp/`](artifacts/power_retention_gdp/README.md) · **Colección Hugging Face (`Apache-2.0`, 6 modelos):** [`Theunixroot/power-retention-vs-gated-deltanet-qwen3-06b`](https://huggingface.co/collections/Theunixroot/power-retention-vs-gated-deltanet-qwen3-06b-6b2386083ebb56856eb8ebea).

Ablación controlada 3×2 (`40.009.728` tokens `longcrawl64` por variante, `seed=0`, `8K→16K`, `KL(base)+CE`). Coste acumulado H100 (`Scaleway H100-1-80G@fr-par-2`, `0,047775 €/min`): **`~31,3 €`** (Fases 1–2 PR/GDN) + **`~19,62 €`** (GDP v1 `~6,58 €`, híbrido v2 `~6,42 €`, 100 % v2 `~6,62 €`) = **`~50,92 €`** totales, todo destruido (`0/0/0`).

| Modelo | PPL held-out | PPL `1K/8K/32K` | Passkey / NIAH medio | `32K` (`N=15` c/u) | HS · ARC-E · PIQA (norm) | ST (`N=192`) | H100 dec. `128K` | Caché total `128K` | GTX 1050 (Win nat.) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | — | `17,0/12,0/11,4` | `100 / 100 %` | `100 / 100 %` | `53,7·65,5·69,9` | `0,2969` | `31,6` | `14.340 MiB` | `4K` / `923 MiB` _(WSL2)_ |
| `pr_100` | `17,21` | `30,8/25,3/27,5` | `20,0 / 11,7 %` | `20,0 / 6,7 %` | `34,1·46,6·61,9` | `0,2135` | `30,8` | `1.019 MiB` | `64K` / `1.551 MiB` _(WSL2)_ |
| `gdn_100` | `24,08` | `34,7/29,3/32,5` | `1,7 / 0,0 %` | `6,7 / 0,0 %` | `33,2·48,1·61,2` | `0,1979` | `39,6` | **`14,0 MiB`** | `64K` / **`489,3 MiB`** (`5,49 tok/s`) |
| `gdp_100_v2` | `21,16` | `32,4/27,1/29,6` | `1,7 / 0,0 %` | `0,0 / 0,0 %` | `33,9·47,9·61,0` | **`0,2917`** | `21,1` | **`14,0 MiB`** | `64K` / `543,6 MiB` (`4,89 tok/s`) |
| `pr_hybrid_3_1` | `12,49` | `27,1/19,5/20,0` | `41,7 / 66,7 %` | `13,3 / 26,7 %` | `34,7·44,1·59,7` | `0,2656` | `32,9` | `4.349 MiB` | `4K` / `1.377 MiB` _(WSL2)_ |
| `gdn_hybrid_3_1` | `12,77` | `27,1/19,8/19,8` | **`93,3`** / `90,0 %` | `73,3 / 66,7 %` | `34,7·47,7·61,1` | `0,2552` | **`41,4`** | `3.595 MiB` | `16K` / `1.002,6 MiB` (`4,20 tok/s`) |
| `gdp_hybrid_3to1` v1 | `13,03` | `27,8/20,5/20,3` | `78,3 / 76,7 %` | `20,0 / 13,3 %` | `34,0·46,1·60,0` | `0,2500` | `24,6` | `3.595 MiB` | `16K` / `1.024,2 MiB` (`3,92 tok/s`) |
| **`gdp_hybrid_3to1_v2`** | **`12,47`** | **`26,4/19,3/19,2`** | `86,7` / **`93,3 %`** | `53,3 / 73,3 %` | **`35,3·48,4·61,2`** | `0,2396` | `23,6` | `3.595 MiB` | `16K` / `1.024,2 MiB` (`3,93 tok/s`) |

- **Autopsia `32K` (`v1 → v2`):** `forensics_32k_v1.json` descartó bugs en `route_a` y aisló saturación de `beta_1 > 1` (`29,28 %`), `max ||S_t||_F = 611` y erosión BF16 en márgenes estrechos (`‖A_t‖₂ ≤ 1`). Con `gdp_beta_scale=1,5`, `b_proj` en `lr=3e-4` y estado recurrente `S` en `FP32`, `32K` combinado saltó de **`5/30` a `19/30` (`p = 0,00048`)**. Frente a `gdn_hybrid_3_1` (`21/30`), no hay diferencia estadísticamente significativa (`Passkey p = 0,45`, `NIAH p = 1,00`).
- **Sistemas y memoria:** en los híbridos 3:1, `3.595,4 MiB` es la **caché total a `128K`** (`3.584,0 MiB` KV BF16 de 7 capas softmax + `10,5 MiB` de estado recurrente FP32 de 21 capas GDP; `5,25 MiB` si fuera BF16). En `nsys 32K`, `fla-core 0.6.1` `route_a` invoca kernels *chunked* en cada paso `T=1` (`357` y `476` llamadas sin ruta `fused_recurrent`). En GTX 1050, la re-medición de GDN en Windows nativo demostró que la brecha de `tok/s` frente a Docker/WSL2 (`0,84 → 4,20` y `3,15 → 5,49 tok/s`) provenía de la orquestación (`230,1 → 21,6 ms`, `10,7×`), con VRAM idéntica al decimal.
- **Estado:** **línea de atención lineal cerrada definitivamente.** Todos los pesos (6 modelos `Apache-2.0`), código ejecutable y `metrics/` viven en Hugging Face.

## 19. `b3_11_razor_probe`: RAZOR frente a REAP en la poda 48/256 de `Qwen4-35B-A3B`, y PLE frente a expertos (0 €, CPU)

Medido con texto dado (*teacher forcing*), sin entrenar, 40 capas. Held-out: los 16 chunks de `b3_4`; OOD: sus 24; 97 preguntas factuales propias.
Detalle, límites y reproducción en [`b3_11_razor_probe/README.md`](b3_11_razor_probe/README.md).

| Expertos · regla · tabla PLE | PPL held-out | PPL OOD | KL OOD | Factuales /97 |
| :--- | ---: | ---: | ---: | ---: |
| 35B | 7,40 | 6,34 | 0 | 76 |
| 48 · REAP sumado · exacta | 26,35 | 18,18 | 1,461 | 24 |
| 48 · RAZOR · exacta | 33,96 | 27,75 | 1,904 | 10 |
| 256 · compactada (303 MB) | 9,07 | 8,34 | 0,499 | 68 |
| 256 · sin PLE | 50,92 | 50,09 | 2,482 | 36 |
| 128 · REAP sumado · compactada | 13,20 | 10,15 | 0,807 | 60 |
| 48 · `v3` (con healing) · tabla entrenada | 16,15 | 14,58 | 1,311 | 15 |

- Con la misma calibración, RAZOR mejora en código (y en razonamiento, 2 fragmentos) y empeora claramente en prosa EN/ES. Frente a `v2` tal cual acierta lo mismo en datos (`10` vs `9`).
- Con 256 expertos, compactar la PLE baja los aciertos de `76` a `68`; a 48 expertos quita además cerca de la mitad de los que quedaban.
- La reparación ridge en forma cerrada de los expertos conservados reduce el error local un `6–10 %` (capas 4, 16 y 28). No se propagó al modelo completo.

**Generación real** (`llama.cpp` en CPU, `Q4_K_M`): el de 128 expertos sin healing (`10,9 GiB`) frente al `v3` publicado, cada uno con su tabla compacta y con la tabla PLE completa del 35B leída desde disco (`--ple`).

| Modelo · tabla PLE | Batería (12) | Datos (97) | HumanEval (41), estricto | HumanEval, aceptando la cerca suelta |
| :--- | ---: | ---: | ---: | ---: |
| 35B (respuestas de `b3_5`) | — | — | 38 | 38 |
| 48 · `v3` · compacta | 10 | 16 | 24 | 28 |
| 48 · `v3` · completa | 10 | 25 | 23 | 25 |
| 128 · sin healing · compacta | 12 | 56 | 32 | 32 |
| 128 · sin healing · completa | 12 | 69 | 35 | 35 |

| 16 peticiones, corrección a ciegas por 2 agentes (ES · ES muestreo · EN) | Tarea bien | Respuesta rota | Usable |
| :--- | :---: | :---: | :---: |
| `v3` · compacta | 6 · 7 · 9 | 2 · 3 · 1 | 5 · 5 · 9 |
| `v3` · completa | 7 · 5 · 9 | 1 · 4 · 0 | 6 · 2 · 9 |
| 128 · compacta | 8 · 8 · 8 | 11 · 11 · 8 | 3 · 4 · 5 |
| 128 · completa | 11 · 11 · 11 | 5 · 10 · 4 | 8 · 3 · 9 |

- El de 128 escribe peor que `v3` (formato roto, palabras inventadas, en español y en inglés). Con la tabla completa hace bien la tarea más veces (11 frente a 5–9 de 16). Con 16 peticiones, ni eso ni las diferencias en «usable» son firmes. Ninguna variante sirve tal cual en español.
- La tabla completa (`Q8_0`, `20,3 GiB`) sube los datos de `v3` de `16` a `25` (p = `0,004`) y los del 128 de `56` a `69` (p = `0,001`), sin entrenar. En `Q4_0` (`10,7 GiB`), medida solo con el de 128, conserva la ganancia en datos (`72`). Construirla exige descargar `41 GB`.
- La ventaja en código del 128 con tabla compacta no es firme (p = `0,29` al aceptar los bloques sin abrir de `v3`).
