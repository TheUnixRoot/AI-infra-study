# Desviaciones de E0a

Formato: fecha · qué cambia respecto a `PREREGISTRATION_E0a.md` · motivo · ¿antes o después de ver datos reales?

- **2026-12-30** · Ejecución de `run.sh --run` **sin `--margins-bf16`** (solo se registra el margen FP32 en `e0a_margins.jsonl`, omitiendo la pasada descriptiva adicional `bf16emu`) · Seguir la invocación indicada en el plan (`./run.sh --run --natural-text <wikitext103_test.txt>`) y evitar duplicar ~3–4+ h adicionales de CPU; la §5 define `bf16emu` únicamente como dato descriptivo y ninguna regla de decisión (`A`, `M1–M5`, `S`) depende de él (`S` usa `delta_bf16`, que **sí** se mide en todas las secuencias a 24K) · **Antes** de ver ningún dato real (anotado mientras `task-2214` ejecutaba `gdn`, sin inspeccionar JSONL parciales).
- **2026-12-31** · Fe de erratas de la §2 (no cambia el diseño): `f27da259` y `b0fe6cfe` son los ids de los objetos de los
  tags `v1` y `v2` en Hugging Face, no sus commits. Los commits resueltos son `8f627e5f` (`v1`) y `97ffa232` (`v2`), como
  recoge `STATE.md`, y los pesos se identifican por su SHA-256 (`e05e0059…`, `8f43c0a8…`), que coincide con el oid LFS de
  cada tag · Detectado al revisar `STATE.md` · **Antes** de ver datos reales.
- **2026-12-31** · `run.sh --analyze` aborta con `ZeroDivisionError`: 4 cabezas de `gdn` y 9 de `gdp_v1` (0 de `gdp_v2`)
  tienen `late_norm == 0.0`. Causa: `e0a_run.records` guarda `norm_trace` con `round(x, 5)` (5 decimales **absolutos**),
  así que una norma `< 5e-6` queda en 0 (fallo del registro, no del modelo). Cambio: `e0a_analyze_guarded.py` ejecuta el
  analizador congelado **sin modificarlo** sobre las cabezas restantes, excluyendo las que tienen un denominador nulo
  (`late_norm` N@24K o R@16K, o máximo N@24K), e informa de la sensibilidad (esas cabezas como `+inf` o como `0`) y de si
  alguna decisión pre-registrada cambiaría. El veredicto de este análisis va a `artifacts/e0a_verdict.json` con el campo
  `guard`. Los umbrales no se tocan y `e0a-prereg` no se mueve · El analizador congelado no contempla una norma nula ·
  **Después** de ver datos: el error apareció al analizar y se vio una salida calculada en memoria con división IEEE.
  En una medición futura el registro debe redondear en cifras significativas, no en decimales.
