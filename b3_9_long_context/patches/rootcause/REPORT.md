# Acierto de prefijo a 80k: fp8 KV (1,06 s) vs bf16 KV (0,75 s) — auditoría de código

Código: `D:\qwen\s0\vllm_read\full\vllm` (vLLM 0.1.dev26393+gf247de72b). Rutas relativas a `vllm/`.
Notación: **[S]** = supuesto, **[C]** = comprobado en código, **[V]** = hay que verificarlo con una medida.

## 0. Geometría del caso (P = 77.680, prompt = 79.728)

| | bf16 (bloque 576) | fp8 (bloque 1.088) |
|---|---|---|
| hash_block_size | 576 (gcd de grupos iguales; sin `--prefix-match-unit`) [C] `v1/core/kv_cache_utils.py:929-933` | 1.088 |
| alineación de acierto | scheduler_block_size (no hay partial hits) [C] `v1/core/kv_cache_coordinator.py:642-649`, `kv_cache_utils.py:824-843` | 1.088 |
| unión de prefijos (junction) | floor a bloque → 77.184 [C] `scheduler.py:662-671` (`mamba_shared_prefix_checkpoint` = False) | 77.248 |
| tokens a recalcular, hermanas 2-5 | 79.728-77.184 = **2.544** | 79.728-77.248 = **2.480** |
| puntos de control del populador (sola, trozos = presupuesto) | múltiplos de 4.608 (b4608) / 9.216 (a2304) → último ≤ P: 73.728 | múltiplos de 4.352 → 73.984 |
| 1.ª hermana | 73.728→77.184 (3.456) + 77.184→79.728 (2.544) = 6.000 tok, 2 pasos | 73.984→77.248 (3.264) + 2.480 = **5.744 tok, 2 pasos** |

Conclusión 1 [C]: **la granularidad 1.088 NO explica el sobrecoste de las hermanas 2-5**: fp8 recalcula 64 tokens *menos* que bf16. El último paso de las hermanas va en **un solo paso** en ambos casos: `last_cache_position` (79.424 fp8 / 79.488 bf16) caería dentro, pero con GDN FLA/FlashInfer `use_internal_checkpoint` es True (`scheduler.py:618-632`, `v1/kv_cache_interface.py:604-625`: col 72≥71, 77.248+1.088≤79.424, 2.176%64=0), así que no hay trozo extra de ~300 tokens. [V: confirmarlo con `num_scheduled_tokens` por paso en el log.]

La retención 2.176/2.304 no tira el estado de la unión: las uniones se conservan siempre (`single_type_kv_cache_manager.py:642-646, 2088-2115`) [C].

## 1. ¿Dónde están los ~300 ms (hermanas 2-5)?

Coste por token recalculado: bf16 0,75 s/2.544 = 0,295 ms/tok; fp8 1,06 s/2.480 = 0,427 ms/tok. A igual trabajo de scheduling, la diferencia está **dentro del paso de forward**, no en cuántos tokens se recalculan.

Desglose estimado (supuestos explícitos):

| Componente | Estimación | Base |
|---|---|---|
| Kernel de atención FlashInfer fp8 vs FA2 (8 capas) | **70-100 ms** | vuestro microbench (59,7 vs 50,9 ms/capa) |
| Página de kernel distinta: FA2 usa página 576 (`MultipleOf(16)` acepta el bloque entero, `flash_attn.py:455-462`, `v1/worker/utils.py:571-572`); FlashInfer en sm89 baja a **64** (`flashinfer.py:641-663`, `utils.py:576-583`) → 1.214 páginas/req, más gather y split-kv distinto | **0-80 ms [S/V]** — el microbench solo es comparable si usó estas mismas páginas (576 vs 64). Si usó 64 en ambos, este término ya está dentro de los 70-100 ms |
| `plan()` de FlashInfer + `_compute_flashinfer_kv_metadata` + `self._plan_copied.synchronize()` (sync GPU→CPU) + `.item()` (`flashinfer.py:1955, 2002-2011, 2057, 2142-2195`) | 2-10 ms por paso, ×1 paso | [S] el plan con 1 petición y 1.214 páginas es CPU barato; la sync serializa CPU/GPU una vez |
| Escritura KV con cuantización fp8 (`reshape_and_cache_flash`) 2.480 tok × 8 capas | <2 ms | [S] memoria trivial |
| Sin explicar por el código Python | **~100-200 ms** | **[V]** El único camino que cambia entre ambas configuraciones es el backend de atención (+ dtype). GDN, MLP FP8, LoRA y muestreo son idénticos. |

Hipótesis más probable para el resto [S]: el microbench (1 capa, 78k+2k) no reproduce el caso real: (a) página 64 vs 576; (b) FlashInfer native con Q bf16 y KV fp8 en sm89 usa el kernel FA2-JIT de FlashInfer con descuantización por tile, sensible a `fixed_split_size`/`disable_split_kv` (`flashinfer.py:2190-2191`); (c) caché L2 caliente en el microbench vs real. **Verificación**: perfil con `VLLM_TORCH_PROFILER_DIR` de una hermana en cada configuración y sumar el tiempo de los kernels `BatchPrefillWithPagedKVCache*` vs `flash_fwd_*`; si la suma explica ~300 ms el problema es 100% kernel y aplica el cambio 3.

## 2. Por qué la 1.ª hermana está en 2,1-2,3 s

La petición que puebla va **sola** → el umbral de troceo se anula (`scheduler.py:788-797`) → trozos de 4.352 → estados GDN solo en múltiplos de 4.352 (`scheduler.py:640-644`, más el checkpoint interno de cola en 79.424). Último estado ≤ P: **73.984**. La 1.ª hermana recalcula **5.744 tokens en 2 pasos** (73.984→77.248 para fijar la unión; 77.248→79.728). 5.744 × 0,427 ms ≈ 2,45 s ≈ lo medido (2,13-2,26 s). En bf16 b4608 serían 6.000 tok → ~1,8 s; a 128k medisteis 2,88 s, coherente.
**[V] Anomalía**: con bf16 `fair-a2304` (presupuesto 9.216) el modelo predice ~1,8 s para la 1.ª hermana y medisteis 0,75 s. Comprobad `usage.prompt_tokens_details.cached_tokens` de esa prueba; si da ≥77.184, el populador de aquella prueba no era equivalente (p. ej. otro orden de envío).

## 3. Cambios propuestos (por orden)

### C1 — Configuración, sin parche: acierto fino y checkpoint exacto en la unión
`--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint`
- Válido: FullAttentionManager y MambaManager soportan búsqueda fina (`single_type_kv_cache_manager.py:880, 1853`); 1.088 y 576 son múltiplos de 64; `prefix_match_unit` comprobado en `kv_cache_utils.py:929-970`.
- Efecto: alineación de acierto 64 (`kv_cache_coordinator.py:642-649`), la unión se guarda en **77.680 exacto** (`scheduler.py:666-671`) → hermanas 2-5 recalculan **2.048** en vez de 2.480: −432 tok ≈ **−185 ms** → fp8 ≈ **0,88 s** [S: 0,427 ms/tok constante]. Elimina además la desventaja de granularidad de fp8 en cualquier otro prefijo (pérdida media 544 tok → 32).
- Verificar: `cached_tokens` = 77.680 en hermanas 2-5; TTFT p95.

### C2 — Parche `mamba_checkpoint_interval.diff`: checkpoints GDN cada `prefix_cache_retention_interval` aunque la petición vaya sola
En `_mamba_block_aligned_split` (`scheduler.py:578-690`) se añade una parada en el siguiente múltiplo del intervalo de retención. Populador: 37 pasos de 2.176 en vez de 19 de 4.352 (+18 pasos ≈ +0,3-0,5 s sobre ~40 s de prefill frío, ~1 % [S]). 1.ª hermana: estado en 76.160 → recalcula 1.520 (hasta 77.680 con C1) + 2.048 = 3.568 tok ≈ **1,5 s** (vs 2,2 s). Con intervalo 1.088: 77.248 → 2.480 tok ≈ 1,06 s, a costa de ~74 pasos en el populador.
- Mejor variante (más trabajo, PR candidata): que el exportador interno de checkpoints de GDN (`MambaPrefillCheckpointExporter`, `qwen_gdn_linear_attn.py:905-911`; `gdn_attn.py:42,217`) exporte **varios** estados por trozo (cada intervalo), no solo el de cola (`kv_cache_interface.py:604`). Así se obtiene la granularidad de C2 sin trocear: 1.ª hermana ≈ 2.048-3.000 tok sin coste extra de pasos.

### C3 — Kernel de atención (si el perfil confirma que los ~300 ms son kernel)
- Probar `fixed_split_size`/`disable_split_kv` para prefill y página 64 vs 1.088 completa en FlashInfer (ajustar `_kernel_block_sizes`, `flashinfer.py:641-663`, para anunciar el bloque del gestor en sm89 si el kernel native lo soporta).
- Alternativa ya medida por vosotros: descuantizar páginas a bf16 + FA2 varlen (47,7 ms/capa, *más rápido que bf16 nativo*). Implementar en `FlashInferImpl.forward` la rama prefill reutilizando `trtllm_prefill_attn_kvfp8_dequant` (`flashinfer.py:308-420`, ya existe para TRT-LLM) y llamar a `flash_attn_varlen_func`. Ganancia estimada: −(59,7-47,7)×8 ≈ **−96 ms** sobre el kernel + lo que el perfil atribuya al camino FlashInfer. Coste: buffer temporal bf16 del contexto (78k×4 KV×256×2×2 B ≈ 320 MB por capa, reutilizable entre capas) — vigilar `gpu-memory-utilization`.

Objetivo combinado [S]: C1 (0,88 s) + C3 (−0,1 s) → ~0,78 s en hermanas 2-5; C1+C2 → 1.ª hermana ~1,5 s (o ~1,0 s con la variante de exportación múltiple).
