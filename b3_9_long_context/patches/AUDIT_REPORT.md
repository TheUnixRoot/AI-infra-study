# Auditoría: KV fp8 en L4 (sm_89) con vLLM 0.1.dev26393+gf247de72b

Rutas relativas a `D:\qwen\s0\vllm_read\full\vllm\`. Solo se ha leído código Python; los kernels compilados (.so de vllm_flash_attn y flashinfer) no están disponibles, así que lo que se dice sobre lo que hay dentro de ellos se infiere de las firmas y comentarios de Python.

## 1. Qué backend se elige y por qué se descarta FLASH_ATTN

**Orden de prioridad en sm_89** (no MLA, causal): `platforms/cuda.py:168-179` da FLASH_ATTN, luego FLASHINFER, luego TRITON_ATTN, luego FLEX_ATTENTION y por último TURBOQUANT. `get_valid_backends` (`cuda.py:420-455`) recorre esa lista y descarta cada backend cuyo `validate_configuration` devuelve motivos. Se queda con el primero válido.

**Por qué se descarta FLASH_ATTN:** `v1/attention/backends/flash_attn.py:531-537`, `supports_kv_cache_dtype`, delega en `fa_utils.py:213-237`. Esa función solo devuelve True en dos casos: FA3 en sm90, o FA4 en sm100 (o en sm90 con head 512). En sm_89, `get_flash_attn_version` (`fa_utils.py:91-…`) elige FA2, porque FA3 solo está disponible en la familia 9.x (`vllm_flash_attn/flash_attn_interface.py:62-69`).

**¿Es hardware o software?** Las dos cosas, pero no es obsolescencia programada.
- El chequeo de software **no es arbitrario**. La interfaz de FA2 no implementa `q/k/v_descale` (`flash_attn_interface.py:276-279`: "Not supported by FA2"; y `:357-366`). Si se quitara el chequeo, FA2 leería los bytes fp8 como si fueran bf16 y daría resultados basura. Relajar `fa_utils.py` sin más **rompe la exactitud**.
- FA3 sí es realmente solo para Hopper: usa wgmma y TMA, instrucciones que sm_89 no tiene. Esto es conocimiento público de FlashAttention-3 y no se puede verificar aquí sin las .so.
- Sin embargo, **Ada sí tiene hardware para esto**: sm_89 tiene MMA FP8 (e4m3/e5m2) y conversión fp8 a f16. Lo que falta es un **kernel**: nadie ha escrito un FA2 con KV fp8. Es un hueco de implementación (falta de trabajo, no una prohibición), y se puede cubrir.

**Backend real:** **FLASHINFER**, siempre que el paquete flashinfer importe en la imagen. Es lo esperable, porque la imagen oficial lo incluye, pero no está verificado aquí. Para confirmarlo, buscar en el log "Using FLASHINFER backend" o la línea de `flashinfer.py:1289` (que imprime los dtypes de q y kv). TRITON_ATTN solo se usaría si FlashInfer fallara al importar.

## 2. Cómo hace cada backend el prefill con KV fp8 en sm_89

**FlashInfer (el que se usa):**
- Q: `get_q_data_type` (`flashinfer.py:1353-1389`). En sm_89, la Q **se queda en bf16** (comentario en `:1383-1384`: "Architectures with only fa2 (e.g. SM89…) cannot consume FP8 queries").
- Prefill: usa `BatchPrefillWithPagedKVCacheWrapper(backend="auto")` (`:1660-1665`), que en sm_89 equivale al kernel fa2 de FlashInfer. Se planifica con `q_data_type=bf16` y `kv_data_type=fp8` (`:2171-2193`). Se ejecuta en `:2853-2861` con `k_scale` y `v_scale`.
- Por tanto **no se descuantiza todo el KV antes**. El kernel lee páginas fp8 y las convierte a bf16 dentro del kernel, en la carga, y después hace el MMA en bf16. La descuantización explícita por páginas (`trtllm_prefill_attn_kvfp8_dequant`, `:308-425`) solo se usa en el camino TRTLLM (SM100).
- El prefill con caché y la decodificación siguen caminos distintos. La decodificación usa `BatchDecodeWithPagedKVCacheWrapper` con tensor cores (`:1700-1730`).
- **Dónde se pierde tiempo (inferencia, no medido por kernel):** el MMA sigue siendo bf16, así que fp8 no aporta FLOPs al prefill. Solo ahorra ancho de banda, y el prefill con 2k tokens de Q sobre 80k de contexto está limitado por cómputo. A eso se suma la conversión fp8 a bf16 dentro del bucle interno, y que el kernel fa2 de FlashInfer probablemente rinde menos que el FA2 de vllm_flash_attn que usabais con bf16 (supuesto). Encaja con lo medido: +8 % de TTFT a 128k y +33 % de TTFT con caché (0,75 s frente a 1,0 s). En la decodificación, en cambio, manda el ancho de banda, y ahí fp8 gana (31,7 ms frente a 40,3 ms).
- Opciones relevantes: `--attention-config.disable_flashinfer_q_quantization` no cambia nada en sm_89, porque la Q ya es bf16.

**TRITON_ATTN** (`triton_attn.py`): admite fp8 en sm_89 (exige ≥ 89, `:517-527`). Hace `view` del caché como fp8 y descuantiza en el kernel unificado (`:676-680`, `:849-906`). Existe un camino con Q cuantizada a fp8 (`supports_quant_query_input`, `:556`, y `:691`), que en teoría podría usar MMA fp8 de Ada vía Triton. No he verificado si se activa con vuestra configuración.

**FLEX_ATTENTION / TURBOQUANT:** quedan por detrás en la prioridad. No los he auditado en detalle. FLEX suele ser más lento (supuesto).

## 3. Arreglos, de menor a mayor esfuerzo

| # | Qué | Ficheros | Riesgo de exactitud | Ganancia | Sonda |
|---|---|---|---|---|---|
| 1 | Flag `--attention-backend TRITON_ATTN` con KV fp8 | ninguno | bajo (mismas escalas) | desconocida: puede mejorar o empeorar el prefill y la decodificación | TTFT con caché de 78k + 2k, TTFT a 128k frío, ITL a 128k; 50 ítems de exactitud |
| 2 | Variar el tamaño de trozo (`--max-num-batched-tokens`) y `prefill_fixed_split_size` / `disable_split_kv` de FlashInfer | config | nulo | pequeña (supuesto) | la misma sonda |
| 3 | **Parche: prefill híbrido.** En sm_89 con KV fp8, descuantizar a bf16 solo las páginas del prefill (kernel Triton existente, `flashinfer.py:381`) y lanzar FA2 bf16 de vllm_flash_attn. La decodificación sigue en FlashInfer fp8 | `v1/attention/backends/flashinfer.py` (ver `.diff`) | bajo: la descuantización es la misma matemática que hace el kernel | debería acercar el TTFT al de bf16 (0,75 s) más el coste de descuantizar. Estimación con supuestos (4 cabezas KV, dim 256, ~300 GB/s): ~1-2 ms por capa × 8 capas ≈ 10-15 ms por petición. **Supuesto, no medido** | test unitario comparando la salida con el camino FlashInfer (diferencia máxima < 1e-2); luego la sonda de TTFT |
| 4 | Kernel FA2 nativo con K/V fp8 (conversión en registro con `cvt` de sm_89), a aportar a vllm-flash-attn | C++/CUDA en vllm-flash-attn | medio | hasta igualar o superar a bf16 en prefill (supuesto) | igual que el 3, más PR aguas arriba |
| 5 | Atención con MMA fp8 en Ada (Q fp8 y P fp8), estilo FA3-fp8 sin wgmma | kernel nuevo | más alto (Q y P cuantizadas) | potencialmente ~2× en el MMA (supuesto teórico) | la misma, más el benchmark completo de 800 ítems |

`kv_cache_dtype_skip_layers` **no sirve**: las 8 capas de atención completa son justo las que tienen KV. Saltarlas equivale a usar KV bf16.

## Recomendación nº 1
Primero, gratis: probar el #1 (`--attention-backend TRITON_ATTN`) con la sonda corta. Si no alcanza el SLO, implementar el #3. Es un parche local y pequeño, reutiliza un kernel de descuantización que ya está en el árbol y el FA2 bf16 que ya usáis. Se puede llevar en un fork y proponer como PR ("sm89: fp8-KV prefill via paged dequant + FA2"). El diff de `sm89_fp8kv_prefill_dequant_fa2.diff` es un **boceto no probado**, con los supuestos anotados en su cabecera (layout NHD frente a HND, block_size 1088 en FA2).
