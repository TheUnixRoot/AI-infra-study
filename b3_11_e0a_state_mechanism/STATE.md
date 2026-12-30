# Estado de E0a (se rellena al congelar)

- Tag `e0a-prereg`: commit `____`
- SHA-256 de los ficheros congelados: `sha256sum PREREGISTRATION_E0a.md e0a_*.py ../tests/test_b3_11_e0a_*.py`
- Checkpoints (SHA-256 de `model.safetensors`):
  - `gdn`: `Theunixroot/Qwen3-0.6B-Base-GatedDeltaNet-Hybrid-3to1@ec4d2b6ceae7c33a0e2bc9be7b8796f2ff5d66f8` · `____`
  - `gdp_v1`: `Theunixroot/Qwen3-0.6B-Base-GatedDeltaProduct-Hybrid-3to1-v2@v1` (`f27da2599de8cdede919bf65032e56c2fecc877a`) · LFS `e05e0059cfc8e3f7…`
  - `gdp_v2`: mismo repo `@v2` (`b0fe6cfe919496d26379381be7aa8901a2f26166`) · LFS `8f43c0a82afec60f…`
- Relleno N: `Salesforce/wikitext@b08601e04326c79dfdd32d625aee71d232d685c3`, parquet SHA-256
  `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`; texto de `fetch_natural.py` SHA-256 `3dbe1b6a8caf5b05c9e3c0ab95c9bbde8dfc9ac3b3709449fe3032c0f21eb882` (lo comprueba el script)
- Entorno: `python -m pip freeze` (torch, transformers, numpy), CPU y número de hilos
- `e0a_validity.json`: `ok = ____`
- Tiempo de la primera secuencia a 24K: `____`
