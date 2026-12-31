# Estado de E0a-32K (se rellena al congelar)

- Tag `e0a32-prereg`: commit `____`
- SHA-256 (blob de git, LF) de los ficheros congelados: `git show e0a32-prereg:<fichero> | sha256sum` para
  `PREREGISTRATION_E0a32.md`, `e0a32_analyze.py`, `e0a_run.py`, `e0a_math.py`, `e0a_tasks.py`, `fetch_natural.py`,
  `tests/test_b3_11_e0a32_analyze.py`, `tests/test_b3_11_e0a32_runner.py`
- Checkpoints y texto natural: los de `STATE.md` (sin cambios)
- Entorno: `pip freeze` (torch, transformers, numpy), CPU y número de hilos
- `artifacts/e0a32/e0a_validity.json`: `ok = ____`
- Tiempo de la primera secuencia de 32K por modelo: `gdn ____`, `gdp_v1 ____`, `gdp_v2 ____`
