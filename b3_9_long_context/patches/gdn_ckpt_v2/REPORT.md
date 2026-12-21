# GDN checkpoints v2: cola fina + exención "one-shot"

Base: vLLM 0.1.dev26393 (`D:\qwen\s0\vllm_read\full\vllm`), parche v1 en
`AI-infra-study\b3_9_long_context\patches\gdn_ckpt`. [C] comprobado en código/test CPU, [S] supuesto, [V] a medir en L4.
Líneas = `vllm\v1\core\sched\scheduler.py` parcheado (este directorio).

## Política
1. **Cola fina** (`VLLM_GDN_CKPT_TAIL=K`): dentro de los últimos K tokens del prompt se corta en múltiplos de `VLLM_GDN_CKPT_TAIL_INTERVAL` (por defecto 1 bloque = 1088); antes, solo el intervalo grueso `VLLM_GDN_CKPT_INTERVAL` (0 = trozos de presupuesto completo). `_gdn_ckpt_cut` :88-112, llamada :697-709, init :556-559.
2. **One-shot** (`VLLM_GDN_CKPT_ONESHOT`, por defecto 1): si es el primer trozo de la petición (`num_computed_tokens == 0`, ruta waiting) y todo lo que queda de prefill cabe en él, no se corta. La hermana (2.480 tras hit 77.248) va en 1 paso; su estado de cola lo guarda el checkpoint interno FLA como antes (`is_mamba_prefill_checkpoint_valid`, `v1/kv_cache_interface.py:603-623`) [C, test T3]. `ONESHOT=0` + solo `INTERVAL` = v1 exacto [C, T1].
   Ojo: con `INTERVAL=1088` (brazo C) ahora las hermanas también van en 1 paso (T5).
3. **Idea (3) descartada** [C]: la retención no crea estados. `retention_interval<=block` devuelve máscara `None` (=denso) en `single_type_kv_cache_manager.py:2098-2100`, y los bloques nulos (estados no escritos) se saltan (`:2530-2535`, `_remove_blocks_in_range :2133-2136`). Con trozos de 4.352 solo existen estados en múltiplos de 4.352.
4. **Coste de la retención 1088** [C/S]: como solo se retienen estados escritos, el coste = nº de finales de trozo: con cola K=8.704 ≈ 16 gruesos + 8 finos ≈ 24-25 bloques de estado por prefijo de 80k (vs ~36 con `-1` y ~73 con C). No aumenta el estado vivo por petición. [S] el modo denso puede afectar a otras rutas (cola parcial `_cache_partial_tail_block`, decode) — vigilar `num_gpu_blocks`/desalojos [V].

## Pasos (test CPU, fp8: bloque 1088, presupuesto 4352)
| modo | pasos 80k | estado ≤ P=77.680 | pasos 128k | Δ frío 128k [S] |
|---|---|---|---|---|
| A sin parche | 19 | 73.984 | 31 | 0 |
| C v1 (1088) | 74 | 77.248 | ~121 | +1,76 s medido |
| **v2 TAIL=8704** | 25 | **77.248** | 37 (+6) | **≈ +0,12 s** |
| TAIL=16320 + INTERVAL=-1 (info) | 45 | 77.248 | 68 (+37) | ≈ +0,7 s, no recomendado |

Calibración sobrecarga/paso [S]: C da 1,76 s/90 pasos ≈ 19,6 ms; B da 0,11/30 ≈ 3,7 ms (incoherente; uso 20 ms, pesimista). TAIL=8704: +6 pasos ≈ +0,12 s (gate +1 s; objetivo +0,5 s) .

Hermanas esperadas [S/V]: 1.ª cached 77.248 → ≈ C (0,94 s); 2-5 en un paso → ≈ A (0,82 s); p95 ≈ 0,94 ≤ 1 s. Supuesto: el prefijo reutilizado cae dentro de los últimos K tokens del populador (K=8.704 cubre sufijos de hasta ~8,7k); si la 1.ª hermana se ramifica antes, cae al grano grueso (estado en múltiplo de 4.352).

## Test
`test_gdn_ckpt_split.py` (criterios en el docstring, fijados antes; revisión tras la 1.ª ejecución documentada: el stub tenía el checkpoint interno apagado y conté mal 128k/T1/T6). Ahora usa la lógica real de validez del checkpoint (alineación 64). Resultado: ALL PASS. `py_compile` OK (scheduler y test) con `D:/apps/ai-infra-study/.venv/Scripts/python.exe`.

## Brazo de prueba (D)
Superponer `vllm/v1/core/sched/scheduler.py` en `/usr/local/lib/python3.14/dist-packages/vllm/v1/core/sched/scheduler.py` y lanzar con:
```
VLLM_GDN_CKPT_TAIL=8704   # (opcional VLLM_GDN_CKPT_TAIL_INTERVAL=1088, VLLM_GDN_CKPT_ONESHOT=1 por defecto)
--prefix-cache-retention-interval 1088   # imprescindible: sin ella 77.248 (bloque impar) no se retiene
```
(mismos flags que A en lo demás: fp8 KV, `--max-num-batched-tokens 4352`, umbral 2176). Verificar [V]: `cached_tokens` 1.ª hermana = 77.248; `num_scheduled_tokens` hermanas = 2.480 en 1 paso; 37 pasos en frío 128k; desalojos.

Ficheros: `vllm\v1\core\sched\scheduler.py`, `gdn_ckpt_v2.diff` (contra `scheduler.orig.py` = original sin parche), `test_gdn_ckpt_split.py`.
