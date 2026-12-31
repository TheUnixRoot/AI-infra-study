# Estado de E0c (se rellena al congelar)

- Tag `e0c-prereg`: commit `____`
- SHA-256 (blob de git, LF; `git show e0c-prereg:<fichero> | sha256sum`): `PREREGISTRATION_E0c.md`, `e0c_analyze.py`,
  `e0a32_analyze.py`, `e0a_run.py`, `e0a_math.py`, `e0a_tasks.py`, `fetch_natural.py`, `tests/test_b3_11_e0c.py`
- Checkpoints y texto natural: los de `STATE.md` (sin cambios)
- Entorno: `pip freeze` (torch, transformers, numpy), CPU y número de hilos
- `artifacts/e0c/e0a_validity.json`: `ok = ____`
- Tiempo de la primera pasada de 32K por modelo: `gdn ____`, `gdp_v1 ____`, `gdp_v2 ____`; total `____`
