# Estado de E0a-32K (congelado en `e0a32-prereg`)

- Tag `e0a32-prereg`: commit `179a4e966f0a5fa340b4bb4070ac8064c3d76894` (tag anotado `38575103a1bb5a8b8f792635834191f2bff9fcc1`, subido a `origin`)
- SHA-256 (blob de git, LF) de los ficheros congelados (`git show e0a32-prereg:<fichero>`):
  - `b3_11_e0a_state_mechanism/PREREGISTRATION_E0a32.md`: `ba2209eb924c5bdadeb16cb687bdd08758c39f4130a275b41e26e4796cd46cdd`
  - `b3_11_e0a_state_mechanism/e0a32_analyze.py`: `f26f7cc32b72bcbca8a899d7936532e69ba8839fbba766b9b84149d71ab84680`
  - `b3_11_e0a_state_mechanism/e0a_run.py`: `cb2536de203c15c442b209573ac6548abf92bdcd384e6446b5b575e322fa0b79`
  - `b3_11_e0a_state_mechanism/e0a_math.py`: `23eac40100b2ee0da550a4698346c3afb267fcf346a5ec0617e4129ceed44e8c`
  - `b3_11_e0a_state_mechanism/e0a_tasks.py`: `4353afb7281a6cad0ee9610ec19b9a40c870de60f2e77d064d5d8772e49be67b`
  - `b3_11_e0a_state_mechanism/fetch_natural.py`: `e0ae781c7c2ca8d361a6745f41084535e4727243de69d04611de6b2f0df6ed1d`
  - `tests/test_b3_11_e0a32_analyze.py`: `a8ee1dbe98b9236e5b6807a6829914de4fce6ae2050ffb01a4930ba2eeef2774`
  - `tests/test_b3_11_e0a32_runner.py`: `15dd33dd35e7670dd9929469b13b8f4a29e85c26455ddaef4166fe048793e4e9`
- Checkpoints y texto natural: los de `STATE.md` (sin cambios)
- Entorno: `torch==2.14.1+cu126`, `transformers==5.26.0`, `numpy==2.4.6`, `huggingface_hub==2.4.0` (Windows 10, Python `3.11.0`, CPU FP32, `CUDA_VISIBLE_DEVICES=-1`); CPU `Intel64 Family 6 Model 158 Stepping 9, GenuineIntel`, `os_cpus=8`, `torch_threads=4`
- `artifacts/e0a32/e0a_validity.json` (relleno N, 1024 tokens): **`ok = true`**
  - `gdn`: `seg=4.77e-5`, `tok=2.29e-5`, `replay=2.30e-7`, `ppl=27.6074`, `beta_scale=[]`
  - `gdp_v1`: `seg=5.82e-5`, `tok=2.57e-5`, `replay=3.71e-7`, `ppl=28.7760`, `beta_scale=[2.0]`
  - `gdp_v2`: `seg=6.01e-5`, `tok=2.67e-5`, `replay=1.82e-7`, `ppl=26.0528`, `beta_scale=[1.5]`
- Tiempo de la primera secuencia de 32K por modelo (relleno R, `seq=3`): `gdn = 552 s` (`16K: 206 s`, `24K: 360 s`), `gdp_v1 = 665 s` (`16K: 268 s`, `24K: 451 s`), `gdp_v2 = 652 s` (`16K: 258 s`, `24K: 438 s`); total 30/30 secuencias: `5 h 17 m 12 s`
