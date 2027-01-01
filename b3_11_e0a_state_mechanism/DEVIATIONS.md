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
- **2026-12-31 · E0a-32K** · `e0a_run.py` cambia tras cerrar E0a: norma en 7 cifras significativas (arregla el redondeo
  absoluto), `--seeds`, margen en cada longitud sobre una copia de la caché (`--margin-all-lengths`) y
  `--no-bf16-replay`. No afecta a los datos ni al análisis de E0a; su `run.sh --analyze`/`--analyze-guarded` solo
  comprueba `PREREGISTRATION_E0a.md` y `e0a_analyze.py` contra `e0a-prereg`, y `run.sh --run` de E0a queda bloqueado (para
  repetir E0a: `git checkout e0a-prereg -- e0a_run.py`). Pre-registro nuevo y tag propio: `PREREGISTRATION_E0a32.md`,
  `e0a32-prereg` · **Después** de ver E0a (la hipótesis de E0a-32K sale de sus datos; se contrasta con semillas nuevas).
- **2026-12-31 · E0c** · `e0a_tasks.py` gana `build_depth` y `R_TEXTS` (aditivo: `build` no cambia, test
  `test_build_unchanged`) y `e0a_run.py` gana `--depths`, con `depth` en registros y claves de reanudación. Por eso
  `--validate32`/`--run32` de E0a-32K quedan bloqueados (E0a-32K está cerrado) y `--analyze32` pasa a comprobar solo
  `PREREGISTRATION_E0a32.md` y `e0a32_analyze.py` (regenera el veredicto idéntico). Pre-registro y tag propios:
  `PREREGISTRATION_E0c.md`, `e0c-prereg` · **Después** de ver E0a-32K (E0c sale de sus huecos).
