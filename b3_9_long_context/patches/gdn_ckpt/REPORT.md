# Checkpoints GDN periódicos para la 1.ª hermana (opt-in `VLLM_GDN_CKPT_INTERVAL`)

Código base: `D:\qwen\s0\vllm_read\full\vllm` (0.1.dev26393+gf247de72b). [C] comprobado en código, [S] supuesto, [V] por medir.

## Diagnóstico (confirma rootcause/REPORT.md)
- Con una sola petición el umbral de troceo se anula: `v1/core/sched/scheduler.py:788-797` [C].
- `_mamba_block_aligned_split` (`scheduler.py:578-690` original) solo corta en bloque, cola, `last_cache_position` y unión; el estado GDN se escribe al final de cada trozo (invariante, ~l.633-638) [C]. Populador fp8: estados en múltiplos de 4.352 → último ≤ P = 73.984 → 1.ª hermana recalcula 5.744 tok.
- Retención (`single_type_kv_cache_manager.py:2088-2115`) [C]: con intervalo 2.176 y bloque 1.088 conserva el bloque de estado que acaba en cada múltiplo de 2.176, más uniones/replay. Hoy la mitad de esos bloques nunca se escribe (trozos de 4.352).

## Opciones
- (c) Config existente: no hay. `--enable-mamba-shared-prefix-checkpoint`/`--prefix-match-unit` solo afinan la unión (ayudan a hermanas 2-5, no a la 1.ª, porque la unión aún no existe cuando llega la 1.ª). Bajar `--max-num-batched-tokens` a 2.176 lo consigue pero penaliza todo batch [C].
- (b) Varios checkpoints por trozo: viable en teoría (FLA `chunk_gated_delta_rule` calcula estados cada 64 tok; `MambaPrefillCheckpointExporter.export`, `model_executor/layers/mamba/checkpoint.py:166-245`, ya admite N filas), **pero** el gestor guarda un único checkpoint por petición (`self._checkpoints[request_id] = (pos, idx)`, `single_type_kv_cache_manager.py:~2296-2302`), `is_mamba_prefill_checkpoint_valid` (`v1/kv_cache_interface.py:604-625`) y `_needs_internal_checkpoint` (`:2180`) solo contemplan la cola, y la reserva de bloques solo uno (`checkpoint_block = int(...)`). Requiere cambiar gestor+metadatos del worker+capa GDN y validar en GPU. Descartado aquí por riesgo; es la PR “buena” a futuro.
- (a) **Elegida**: cortar trozos en múltiplos de un intervalo alineado a bloque. Solo scheduler, testeable en CPU.

## Parche
`vllm/v1/core/sched/scheduler.py` (+`gdn_ckpt_interval.diff`). Env `VLLM_GDN_CKPT_INTERVAL`: vacío/0 = original; `-1` = usa `prefix_cache_retention_interval`; N>0 = N redondeado a bloque. El corte se aplica justo tras `end = start + num_new_tokens`, **antes** del test de checkpoint interno, para que un trozo cortado no se trate como final (el borrador lo hacía dentro de `if end < prefill_end`, que no corta el último trozo: con 1.088 se saltaba 77.248 — lo detectó el test). Nunca corta en `prefill_end`; la cola sigue con el checkpoint interno.

## Ganancia / coste (fp8, prompt 79.728)
| modo | pasos populador | último estado ≤ P | recálculo 1.ª hermana | TTFT 1.ª [S, 0,36-0,43 ms/tok] |
|---|---|---|---|---|
| original | 19 | 73.984 | 5.744 | ~2,0 s (medido 1,81-2,14) |
| `-1` (2.176) | 37 | 76.160 | 3.568 | ~1,3-1,5 s |
| `1088` + `--prefix-cache-retention-interval 1088` | 73 | 77.248 (= unión) | 2.480 | ~0,9 s (≈ hermanas 2-5) |

Coste en frío [S]: el trabajo de atención/GDN total es igual; se paga sobrecarga fija por paso (~10-25 ms: plan FlashInfer, lanzamientos, muestreo, menor eficiencia GEMM) → `-1`: +18 pasos ≈ +0,2-0,45 s; `1088`: +54 pasos ≈ +0,5-1,4 s [V]. bf16 (bloque 576, ret. 2.304): `-1` → estado 76.032, recálculo 3.696; `576`+retención 576 → 77.184, ~138 pasos (no recomendado; probar 1.152).

Memoria KV [C/S]: cada estado retenido ocupa un bloque del pool compartido. `-1`: los estados ya se contaban en la retención; ahora se escriben ~18 más por prefijo de 80k (≈18 bloques ≈ 19,6k tok-equivalentes de capacidad, liberables por LRU, no revienta el KV: el estado vivo por petición no cambia). `1088` exige retención 1.088 → ~73 bloques de estado por prefijo de 80k (vs ~36); vigilar `num_gpu_blocks` / desalojos [V]. Sin retención 1.088, el estado en 77.248 (bloque impar) **no** se conserva.

## Test (CPU)
`test_gdn_ckpt_split.py`: extrae por `ast` las funciones parcheadas y simula al populador solo. Criterios fijados antes (en el docstring): sin env = original (múltiplos 4.352, 73.984); `-1` → múltiplos de 2.176, 76.160; `1088` → 77.248; finales alineados a bloque. Resultado: ALL PASS (pasos +1 vs producción porque el stub desactiva el checkpoint interno de cola). `py_compile` OK.

## Superponer en la imagen
`vllm/v1/core/sched/scheduler.py` → `/usr/local/lib/python3.14/dist-packages/vllm/v1/core/sched/scheduler.py`. Lanzar con `VLLM_GDN_CKPT_INTERVAL=-1` (o `1088` + `--prefix-cache-retention-interval 1088`). Verificar [V]: `cached_tokens` 1.ª hermana = 76.160 / 77.248; log de `num_scheduled_tokens` del populador.
