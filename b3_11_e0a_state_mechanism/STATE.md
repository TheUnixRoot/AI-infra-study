# Estado de E0a (congelado en `e0a-prereg`)

- Tag `e0a-prereg`: commit de este fichero (`git rev-parse e0a-prereg`)
- SHA-256 de los ficheros congelados:
  - `PREREGISTRATION_E0a.md`: `16432a07d0790bba8e4354cbd88a62ecc31f0839fce5db9f56f5cb619b5e2ea8` (copia de trabajo de Windows con CRLF; el
    blob del tag, en LF, es `a6975a0e13623b72…`: mismo contenido, `.gitattributes` no fuerza LF en `*.md`)
  - `e0a_analyze.py`: `42a2e7c442ba4e1f9e7ad878dd4c57029731cfc91c45773ed30005bdb535b496`
  - `e0a_math.py`: `23eac40100b2ee0da550a4698346c3afb267fcf346a5ec0617e4129ceed44e8c`
  - `e0a_run.py`: `77db0e9ada2df588c3e33474fe93ae88bb5f5b17c09e5e89c7e114b63f9432a2`
  - `e0a_tasks.py`: `4353afb7281a6cad0ee9610ec19b9a40c870de60f2e77d064d5d8772e49be67b`
  - `fetch_natural.py`: `e0ae781c7c2ca8d361a6745f41084535e4727243de69d04611de6b2f0df6ed1d`
  - `../tests/test_b3_11_e0a_analyze.py`: `1388d7b34222c495e9b5984cfdc5226eb467d76fce3b59c3c0edb4917dd1fa88`
  - `../tests/test_b3_11_e0a_math.py`: `9d03087c81e221fd29ca9dbfd29961d6cd35eccbd8f576f3691ca8acc492001b`
- Checkpoints (SHA-256 real verificado de `model.safetensors`):
  - `gdn`: `Theunixroot/Qwen3-0.6B-Base-GatedDeltaNet-Hybrid-3to1@ec4d2b6ceae7c33a0e2bc9be7b8796f2ff5d66f8` · `0201175d9673ff313de2dde219302d4c4ab91c6d3edf7ca321b46311338b07c3` (`1,192,833,104 B`)
  - `gdp_v1`: `Theunixroot/Qwen3-0.6B-Base-GatedDeltaProduct-Hybrid-3to1-v2@v1` (commit `8f627e5fd4e34be4ecf3749191be7149c0baf736`, tag `f27da2599d`) · `e05e0059cfc8e3f7df6ec8c0cc583e03c7a4b3e17fe041d885e1c1114fb53040` (`1,281,267,576 B`)
  - `gdp_v2`: `Theunixroot/Qwen3-0.6B-Base-GatedDeltaProduct-Hybrid-3to1-v2@v2` (commit `97ffa2328f36f29ca868f47d44cf96c1eed199a7`, tag `b0fe6cfe91`) · `8f43c0a82afec60f6dc0c04234c81b60e70e305055c4ad771049ee55f0ba5af1` (`1,281,267,576 B`)
- Relleno N: `Salesforce/wikitext@b08601e04326c79dfdd32d625aee71d232d685c3`, parquet SHA-256
  `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`; texto de `fetch_natural.py` SHA-256 `3dbe1b6a8caf5b05c9e3c0ab95c9bbde8dfc9ac3b3709449fe3032c0f21eb882` (`1,273,554` caracteres, coincidencia exacta)
- Entorno: `torch==2.14.1+cu126`, `transformers==5.26.0`, `numpy==2.4.6`, `huggingface_hub==2.4.0`, `pyarrow==26.0.1` (Windows CPU FP32, `CUDA_VISIBLE_DEVICES=-1`); CPU `Intel64 Family 6 Model 158 Stepping 9, GenuineIntel`, `os_cpus=8`, `torch_threads=4`
- `e0a_validity.json` (relleno N, 1024 tokens): **`ok = true`**
  - `gdn`: `seg=4.77e-5`, `tok=2.29e-5`, `replay=2.30e-7`, `ppl=27.6074`, `beta_scale=[]`
  - `gdp_v1`: `seg=5.82e-5`, `tok=2.57e-5`, `replay=3.71e-7`, `ppl=28.7760`, `beta_scale=[2.0]`
  - `gdp_v2`: `seg=6.01e-5`, `tok=2.67e-5`, `replay=1.82e-7`, `ppl=26.0528`, `beta_scale=[1.5]`
- Tiempo de la primera secuencia a 24K (relleno R, `seq=0`): `gdn = 411 s`, `gdp_v1 = 567 s`, `gdp_v2 = 540 s` (total 18/18 secuencias: `2 h 34 m 57 s`)
- `e0a_verdict.json` (`./run.sh --analyze-guarded`): `verdict = OK`, `excluidas = 16`, `decision_flips = []`, `robust = true`, `anomaly_reproduced_le_24K = false`, `M1..M5 = false`, `S = false`
