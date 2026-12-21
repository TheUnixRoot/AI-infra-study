# Parche sm_89 + KV FP8: prefill con descuantización + FA2 (vLLM 0.1.dev26393+gf247de72b)

Ficheros:
- `flashinfer.py`: copia parcheada de `vllm/v1/attention/backends/flashinfer.py`.
- `flashinfer.diff`: `diff -u` contra el original (6 hunks, solo se cambia 1 línea existente: `if isinstance(` pasa a `elif isinstance(`).
- `test_sm89_fp8_prefill.py`: test de corrección y tiempos para GPU sm_89 (no se ha ejecutado).

Se activa con `VLLM_SM89_FP8KV_PREFILL_FA2=1` (se lee una vez, al importar el módulo). Además tienen que darse todas estas condiciones: capacidad 8.9, cache fp8, sin DCP, sin sinks, `window_left == -1`, sin softcap, Q en bf16/fp16, head_dim ≤ 256, prefill causal y sin mm_prefix. En cualquier otro caso `sm89_fa2` queda en `None` y se ejecuta exactamente el código original.

## Cambios respecto al boceto y motivos

1. **KV ragged (no paginado) en lugar de páginas “mock” + `block_table`.** El kernel Triton nuevo (`_sm89_fp8kv_dequant_ragged_kernel`) escribe K y V en dos buffers contiguos `[total_k, H_kv, D]` (los tokens de la petición b en `cu_seqlens_k[b] … +seq_lens[b]`). Después se llama a `flash_attn_varlen_func(..., cu_seqlens_k=…)` sin `block_table`. Con esto:
   - desaparece la duda del block_size (16/64/1088) en FA2 paginado: la ruta varlen no paginada no tiene restricciones de página;
   - el resultado ya está en NHD contiguo (stride(-1)==1), sin permutaciones ni copias adicionales;
   - solo se escriben los tokens válidos (< seq_len); no queda memoria sin inicializar dentro del rango que lee FA2.
2. **No se reutiliza `trtllm_prefill_attn_kvfp8_dequant`.** Ese kernel usa `tl.arange(0, block_size*head_size)` (flashinfer.py original:340), que exige potencia de 2: con página 1088 no compila. Además espera la vista `(B,2,H,N,D)` y escribe HND. El kernel nuevo recorre la página por tiles `BLOCK_N` (potencia de 2, con máscara) y `BLOCK_D = next_pow2(D)`, así que vale para cualquier tamaño de página. El kernel original sigue igual y SM100 no cambia.
3. **El origen es la vista lógica `kv_cache` `[B, H, N, 2D]` que recibe `forward`, indexada con sus strides reales.** No se usa `permute(0,1,3,2,4)` del boceto (suponía `(B,2,N,H,D)`, y esa forma no existe en esta versión). Así funciona con cualquier layout físico (LBNHC=NHD por defecto, LBHNC, BLNHC…) y con páginas acolchadas (padding).
4. **Metadatos:** dataclass `Sm89Fp8KvFa2Prefill` dentro de `FIPrefill.sm89_fa2`, en lugar de 5 campos sueltos. `seq_lens` y `cu_seqlens_k` salen de `kv_lens_prefill_cpu` (CPU, exactas; son las mismas longitudes con las que se planifica FlashInfer) y se suben con una sola copia pinned/non_blocking. No provocan sincronización de GPU. `cu_seqlens_q` se calcula en GPU sobre `self.qo_indptr_prefill`, igual que hace la rama TRTLLM.
5. Se mantiene `prefill_wrapper.plan(...)`. Su resultado no se usa en el camino nuevo, pero los `assert` de `forward` leen atributos del wrapper. Coste: solo CPU. Una optimización posible es saltarse `plan` cuando `sm89_fa2` está activo y relajar esos asserts.

## Supuestos verificados (líneas del fichero ORIGINAL salvo que se indique)

| Supuesto | Evidencia |
|---|---|
| `forward` recibe la vista lógica `[num_blocks, H, N, 2*D]` (K y V juntos en la dim de contenido, K primero) | docstring de `forward` (flashinfer.py:2562); `kv_cache.permute(layer_view_order)` + `split(hs, dim=-1)` (2676-2709); `create_kv_cache_views` construye `[B,H,N,C]` lógico con `as_strided` (kv_cache_interface.py:358-420, 299-315) |
| Layout físico: por defecto LBNHC = NHD; los strides pueden ser arbitrarios (y estar acolchados) | backends/utils.py:210-237; kv_cache_layout.py:23-37; kv_cache_interface.py:320-355 |
| El caché fp8 llega como uint8 y se ve como `float8_e4m3fn` antes del prefill | flashinfer.py:2648-2656 |
| En sm_89 el tamaño de página del backend (`self.page_size = kv_cache_spec.block_size`) es el bloque de kernel (16/32/64), no 1088, salvo layouts con el bloque más externo | flashinfer.py:641-663 (`_kernel_block_sizes` → [16,32,64] fuera de SM100), 1106; worker/utils.py:681-735; kv_cache_interface.py:376-395 (1088 se parte en 17 bloques de 64). El kernel nuevo vale para cualquier tamaño |
| El block_table del builder está en unidades de bloque de kernel; filas `[prefill_start:num_reqs]` | flashinfer.py:1848-1850, 2058, 2160 |
| `kv_lens_prefill_cpu`, `qo_indptr_prefill_cpu`, `prefill_start`, `num_prefills`, `use_mm_prefix`, `qo_indptr`, `block_table_tensor`, `page_size` existen en el ámbito de la rama nativa | flashinfer.py:1824, 1847-1852, 2019-2023, 2129-2136 |
| `self.use_dcp`, `self.has_sinks`, `self.window_left`, `self.logits_soft_cap`, `self.q_data_type_prefill`, `self.head_dim`, `self.cache_dtype`, `self.qo_indptr_prefill` (int32) en el builder | 1094, 1241-1256, 1105, 1151-1152, 1310-1312 |
| En sm_89 con cache fp8, Q de prefill = dtype del modelo (bf16). FA2 no acepta Q fp8, pero aquí no hace falta | `get_q_data_type` 1374-1388 |
| Salida: `out_prefill = output[num_decode_tokens:]`, 3D `(n, Hq, D)`, mismo dtype que q (la fusión de cuantización de salida solo existe con TRTLLM, assert en 2610-2612) | 2822-2830, 2604-2612 |
| Escalas: `layer._k_scale` / `_v_scale` son tensores de 1 elemento, igual que los que usa la ruta TRTLLM con el kernel de descuantización | 2941-2946 |
| `flash_attn_varlen_func`: varlen con `cu_seqlens_k` (int32, sin `seqused_k`), `causal` alineado abajo a la derecha (es lo correcto para un prefill con contexto), `softmax_scale`, `out=`, `fa_version=2`; aplica `maybe_contiguous` a q/k/v | vllm_flash_attn/flash_attn_interface.py:176-305, 306-314, 353-354, 356-395 |
| GQA nativo en FA2: la cabeza q h usa la cabeza kv `h // (Hq/Hkv)`, el mismo orden que FlashInfer y `repeat_interleave` | flash_attn_interface.py:221-224 |
| CUDA graphs: en sm_89 (`_use_fa2_native_decode()` = True) el soporte es `UNIFORM_BATCH`, es decir, solo se capturan batches uniformes de decode. Los batches con prefill van en piecewise y la atención es eager. torch.compile no traza `forward` (comentario “executed in eager-mode”) | flashinfer.py:160-162, 1410-1415, 2636-2643 |
| FA2 paginado acepta páginas múltiplo de 16 (solo importa para la comparación del test) | `FlashAttentionBackend.get_supported_kernel_block_sizes` → `[MultipleOf(16)]` (flash_attn.py:455-462). El parche no usa FA2 paginado |
| Sin GPU-sync en build: solo `.max()`/`int()` sobre tensores CPU | código añadido (parcheado 2358-2400) |

## Sin verificar (requiere GPU / la imagen)

- Que los .so (`_vllm_fa2_C.varlen_fwd`) acepten head_dim 256 en bf16 en sm_89 por la ruta varlen no paginada. Es la ruta estándar de FA2, así que es muy probable.
- Que Triton en sm_89 haga bien `float8e4nv → fp32` (el kernel existente solo se usaba en SM100). Triton soporta fp8e4nv desde sm_89.
- La geometría real de Qwen3.5-4B (Hq=16, Hkv=4, D=256 se han supuesto; no hay config.json en disco). El test permite cambiarlas con `NUM_Q_HEADS/NUM_KV_HEADS/HEAD_DIM`.
- La ganancia real. Coste extra por capa y chunk ≈ leer ctx·Hkv·2D bytes en fp8 y escribir el doble en bf16 (80k tokens, Hkv=4, D=256: ~170 MB de lectura y ~340 MB de escritura por capa, ~1-2 ms en L4; ×8 capas ≈ 10-15 ms por chunk), frente a ~250 ms de diferencia medida. Memoria temporal: ~340 MB por capa (el caching allocator la reutiliza). Entra en el profiling de memoria solo si el profiling ejecuta un prefill largo.
- Con chunked prefill, cada chunk vuelve a descuantizar todo el contexto en cada una de las 8 capas. Está incluido en la estimación anterior.
- Que el planificador no ponga `causal` como tensor (modelos de difusión): en ese caso el código ya va por TRTLLM o lanza error, y el parche exige `causal is True`.

## Cómo superponerlo en la imagen

Destino: `/usr/local/lib/python3.14/dist-packages/vllm/v1/attention/backends/flashinfer.py`

```dockerfile
FROM <imagen-actual>
COPY flashinfer.py /usr/local/lib/python3.14/dist-packages/vllm/v1/attention/backends/flashinfer.py
RUN python -c "import vllm.v1.attention.backends.flashinfer as m; print(m.sm89_fp8kv_dequant_ragged)"
ENV VLLM_SM89_FP8KV_PREFILL_FA2=1
```

Si hay un `__pycache__` previo, Python lo invalida porque cambia el mtime y el tamaño. Validación en la GPU:
`python test_sm89_fp8_prefill.py` (debe imprimir `ALL OK`). Al arrancar, el log debe mostrar `SM89 FP8-KV prefill uses dequant + FA2`. Después hay que medir el TTFT con 78k en caché + 2k nuevos.
