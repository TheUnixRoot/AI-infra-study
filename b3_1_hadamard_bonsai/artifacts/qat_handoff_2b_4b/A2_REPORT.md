# A2 REPORT — KL-QAT handoff (continuation)

## Done (in the requested order)
1. `AUDIT_HANDOFF.md`, `RUN_ON_SCALEWAY.md`, this report written first.
2. `make_manifest.py` (writes `manifest.json`, SHA-256 of every package file excluding `__pycache__` and the manifest; `--check` mode, rc 0/1). Run: see Results.
3. Failing test `cli_resume_from_is_deterministic_micro_tandas` diagnosed and fixed (test defect, no trainer bug).
4. `verify_offline_report.json` regenerated from a live run; manifest regenerated and `--check` re-run after that.

## Diagnosis of `resume.pt model state differs: ['token_embd.weight']`
Experiments (tiny 4b-like fixture, CPU, fp32, 4 steps):
* The difference is 233 of 524288 values, max |diff| 4.4e-11 (values up to 0.17): last-bit rounding level, only in `token_embd.weight` (the tied embedding/head, whose backward is a
  large reduction). Step counters, LR per group, optimiser param-group ids/order were identical after the 2+2 resume; final pack and per-step losses are bit-identical.
* Control: two UNINTERRUPTED 4-step runs with default threading ALSO differ (`token_embd.weight`, `token_embd.d`). So resume is not the cause.
* With `OMP_NUM_THREADS=MKL_NUM_THREADS=1` two uninterrupted runs are bit-identical.
Conclusion: float non-associativity of multi-threaded CPU reductions (embedding/head backward), not a tied-master alias, optimiser-ordering, RNG/data-cursor, LR-schedule or Adam-step bug.
Fix: the test now runs its three trainings with `torch.set_num_threads(1)` (restored afterwards). The comparison stays strictly bitwise (pack, per-step losses, every `resume.pt`
model tensor, every Adam moment); nothing was loosened. Consequence to note for GPU runs: CUDA `embedding` backward / atomics are also non-deterministic, so on GPU a resumed run is
statistically, not bitwise, equivalent to an uninterrupted one. The trainer was not modified.

## Honest limits
* `fla` path untestable on CPU (CPU tests use the torch GDN reference); GPU Gate 0 has an fla-vs-torch parity check, NOT EXECUTED here.
* 4B GTX-1050 VRAM <= 1.90 GiB UNPROVEN (offline estimate 2.01 GiB at `-ub 512`); measurement plan in AUDIT_HANDOFF.
* 4B on one 80 GB H100: ESTIMATE 104.7 GiB with full tied-embedding training -> needs `--embd-mode scales` or more memory. 2B ESTIMATE 55.3 GiB.
* No measured PPL / VRAM / throughput / leak exist. All TARGETs are "to be verified".

## Results (real output of this session)
* `py_compile` of all package `.py` files: rc 0.
* `verify_offline.py`: rc 0, **21 passed / 0 failed / 21 total** in 61.7 s (CPU, torch 2.14.1+cu126, tiny random-weight fixtures; not a measurement of the real models).
* `make_manifest.py` then `make_manifest.py --check`: see final message of the session (hash of this very file is part of the manifest, so the check result cannot be embedded here).
