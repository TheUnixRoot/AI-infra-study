# Estado de E0c (congelado en `e0c-prereg`)

- Tag `e0c-prereg`: commit `b1ba9a12d6d01bdac29be37d236b29152b37ec02` (tag anotado `4e6429d6a4833a4130f10b442c84500018ce5744`, subido a `origin`)
- SHA-256 (blob de git, LF; `git show e0c-prereg:<fichero> | sha256sum`):
  - `b3_11_e0a_state_mechanism/PREREGISTRATION_E0c.md`: `09adb5a4eb9d9042201525e0531a59476059120280293b4159f32ed94c4581dd`
  - `b3_11_e0a_state_mechanism/e0c_analyze.py`: `be4c7800bb253f4f61cc123462dfbb812c78a772dc3866f98f5e235d7af387b0`
  - `b3_11_e0a_state_mechanism/e0a32_analyze.py`: `f26f7cc32b72bcbca8a899d7936532e69ba8839fbba766b9b84149d71ab84680`
  - `b3_11_e0a_state_mechanism/e0a_run.py`: `892b2b2f03c3cd4dffce74655e519650114d587ce813ae4f9170f8f7a38e53d9`
  - `b3_11_e0a_state_mechanism/e0a_math.py`: `23eac40100b2ee0da550a4698346c3afb267fcf346a5ec0617e4129ceed44e8c`
  - `b3_11_e0a_state_mechanism/e0a_tasks.py`: `82d9d7a4bceec4fd5bd329237fa5eedddc04526246f3afe0d5cc4f6508dfce20`
  - `b3_11_e0a_state_mechanism/fetch_natural.py`: `e0ae781c7c2ca8d361a6745f41084535e4727243de69d04611de6b2f0df6ed1d`
  - `tests/test_b3_11_e0c.py`: `5ddccdd0a49c1d5fdb7b1b8a7a72f8ddaa5ffb1d7921f21aee3238b18f564c3d`
- Checkpoints y texto natural: los de `STATE.md` (sin cambios)
- Entorno: `torch==2.14.1+cu126`, `transformers==5.26.0`, `numpy==2.4.6`, `huggingface_hub==2.4.0` (Windows 10, Python `3.11.0`, CPU FP32, `CUDA_VISIBLE_DEVICES=-1`); CPU `Intel64 Family 6 Model 158 Stepping 9, GenuineIntel`, `os_cpus=8`, `torch_threads=4`
- `artifacts/e0c/e0a_validity.json` (relleno N, 1024 tokens): **`ok = true`**
  - `gdn`: `seg=4.77e-5`, `tok=2.29e-5`, `replay=2.30e-7`, `ppl=27.6074`, `beta_scale=[]`
  - `gdp_v1`: `seg=5.82e-5`, `tok=2.57e-5`, `replay=3.71e-7`, `ppl=28.7760`, `beta_scale=[2.0]`
  - `gdp_v2`: `seg=6.01e-5`, `tok=2.67e-5`, `replay=1.82e-7`, `ppl=26.0528`, `beta_scale=[1.5]`
- Tiempo de la primera pasada de 32K por modelo (`R1`, `seq=8`, `depth=0.25`): `gdn = 546 s`, `gdp_v1 = 654 s`, `gdp_v2 = 646 s`; total 48/48 pasadas: `8 h 20 m 39 s`
