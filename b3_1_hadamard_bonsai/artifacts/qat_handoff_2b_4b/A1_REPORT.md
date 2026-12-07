# A1 report — N3A-1 2B/4B parametrisation (offline)

## Scope (files that belong to A1)
Created: `N3A1_NOTES.md`, `RUN_N3A1_2B_4B.md`, `n3a1_config.py`, `n3a1_dims.json`, `n3a1_golden_2b.json`, `n3a1_regression.py`,
`n3a1_head_equiv.py`, `artifacts/qat_handoff_2b_4b/A1_REPORT.md`, `AUDIT_HANDOFF.md` (all under `b3_1_hadamard_bonsai/`), `tests/test_n3a1_qat_handoff.py`.
Modified (tracked): `gptq_ternary.py`, `prepare_n3a_calib.py` (`--model-size 2b|4b`, `--gdn-v-order`, 4b calib manifest/paths).
NOT from A1 (pre-existing/other milestones, untouched by this work): `.gitignore`, `docs/pdf/sections/ext/c3_e4_ext.typ`,
`research_chatroom/worker_*.py`, `b3_5_bonsai_lora_agents/`, `b3_6_prelude_prune_n3a1/`, `tests/test_prelude_prune.py`, root `.tmp/`.

## Fixes after the REJECT
1. `leak_gate`: the float boundary bug (`50.15-50.0 = 0.14999999999999858` passed a strict `<`) is fixed by rounding the leak and the
   threshold to 9 decimals before comparing. `leak_gate(50.0, 50.15)` now returns `passed=False`; the rule is |leak| < max_leak (strict).
2. 2B-unchanged proof no longer relies only on self-made goldens: `n3a1_head_equiv.py` reads `git show HEAD:...gptq_ternary.py` (read-only),
   imports it as a separate module and compares 6 sha256 fingerprints (snap_twn, gptq n3a1/n3a2, asymmetric target, Hadamard fold,
   GDN core with n_k==n_v) with the working tree. Result: all identical. Also wired as `Regression2BvsHead` in the test module.
3. Scope statement above.
4. Estimator constants are ESTIMATE only (see risks); they are not measurements.

## Checks actually run (output seen)
* `py_compile` on config, head_equiv, regression and the test file: rc=0 (gptq_ternary.py and prepare_n3a_calib.py also rc=0 earlier in this session).
* `python -m unittest tests.test_n3a1_qat_handoff`: `Ran 29 tests in 0.615s — OK`.
* `python b3_1_hadamard_bonsai/n3a1_head_equiv.py`: `outputs_identical_vs_HEAD: true, n_outputs: 6, differing: []`.
* Offline analytic values (computed by `n3a1_config.py`): 2B payload 482.86 MiB (equals `quant size = 482.86 MiB` in `.build/logs/quant_N3A1_gptq.log`),
  file estimate 493.30 MiB (README: 493.3); 4B payload 1082.83 MiB, file estimate 1093.30 MiB (ESTIMATE, to be verified).
  Hadamard B=512: no non-multiples in any folded width (2B {2048, 6144}; 4B {2560, 4096, 9216}); g128 valid.

## NOT EXECUTED (orchestrator, see `RUN_N3A1_2B_4B.md`)
BF16 download, F16 conversion, calibration tokenisation, GPTQ on real weights, `llama-quantize`, PPL, leak measurement, peak VRAM, special-token check on a
real GGUF, validation of the 4B GDN V-head order against real weights, all Docker/GPU work.

## Risks
* **4B VRAM**: the offline estimate is 2.01 GiB at `-c 2048` (weights 1082.8 + KV 64 + recurrent 50.3 + compute 613 + CUDA ctx 250 MiB), i.e. ABOVE the 1.90 GiB target
  (`fits_estimate=false`). Constants (250 MiB context, compute buffer scaled from the 2B logs, slack) are assumptions; measurement may differ. Mitigations to test:
  smaller `-ub`, tied-output F16 dequant buffer (~969 MiB for 2B per README L67) avoidance, partial offload. The 4B target may not be achievable; do not claim it.
* 4B GDN V-head order (tiled vs grouped) and K->V head repeat are implemented from the llama.cpp layout but unvalidated on real weights.
* Golden hashes depend on the torch version (test skips on mismatch; the HEAD comparison does not depend on goldens).
* 4B leak/PPL are unknown; targets are TARGET (to be verified).
