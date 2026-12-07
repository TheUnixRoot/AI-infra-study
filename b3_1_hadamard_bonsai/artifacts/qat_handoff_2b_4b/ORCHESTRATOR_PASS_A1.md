# ORCHESTRATOR PASS — milestone A1 (N3A-1 2B/4B parametrisation)

Verdict: **PASS (with binding amendments for A2)**. Independent audit by the orchestrator:

Verified independently
- `py_compile` of `n3a1_config.py`, `gptq_ternary.py`, `prepare_n3a_calib.py`: OK. `python -m unittest tests.test_n3a1_qat_handoff`: **29 tests OK (0.6 s)**; the tests write only into a `TemporaryDirectory` under `b3_1_hadamard_bonsai/.tmp` and leave the real `.build/tmp/calib_n3a_*` (dated 2026-11-27) untouched.
- 2B reproduction: `n3a1_config` payload 482.86 MiB equals `quant size = 482.86 MiB` in the real log `.build/logs/quant_N3A1_gptq.log:425`; file estimate 493.30 MiB equals the validated 493.3 MiB.
- 2B/4B dims table equals the real HF `config.json` (2B: d=2048, ffn=6144, 24 layers, 8/2 heads, linear K/V heads 16/16; 4B: d=2560, ffn=9216, 32 layers, 16/4 heads, linear K/V heads 16/32, vocab 248320, tied).
- `leak_gate(50.0, 50.15)` is `passed=False` and `leak_gate(50.0, 50.149)` is `passed=True` (strict `< 0.15`, float-safe). Special tokens 248045/248046/248068/248069 defined and asserted.
- 2B path unchanged vs `git HEAD` (`n3a1_head_equiv.py`: 6 fingerprints identical). Hadamard B=512: no non-multiple folded width in 2B {2048, 6144} or 4B {2560, 4096, 9216}.
- No writes outside `b3_1_hadamard_bonsai/` + the test file; nothing run on GPU/Docker; no invented measurements.

Binding amendments for A2 (and RUN notes)
1. **4B VRAM**: the offline estimate is 2.01 GiB at `-ub 512` (> 1.90 target). The 613 MiB compute buffer scales with `-ub`; the A2 `RUN_ON_SCALEWAY.md`/`AUDIT_HANDOFF.md` must state the 4B GTX-1050 target is **unproven** and list the measurement plan: `-ub 128/256`, `q8_0` KV, tied-output dequant buffer. Never claim `<= 1.90 GiB` for 4B before it is measured.
2. **4B gated-DeltaNet V-head order** (tiled vs grouped; linear K/V heads 16/32): the QAT forward in A2 MUST implement the same layout switch as `gptq_ternary.Qwen35Config.v_tiled` and test both on a tiny synthetic model (equal-head 2B case unchanged).
3. The QAT student for 4B has 32 layers with 24 linear-attention + 8 full-attention layers: `fla` required (2B has 24 layers, 18 linear + 6 full).
4. The orchestrator, not the worker, will validate 4B V-head order on real weights (RUN_N3A1_2B_4B.md step), before any Scaleway spend.

A2 is released.
