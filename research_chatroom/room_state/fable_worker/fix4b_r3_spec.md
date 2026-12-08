# TASK (round 3, FRESH): corrections from an independent review of the Qwen3.5-4B KL-QAT fix

IMPORTANT: reason briefly (earlier rounds lost most of their output budget to reasoning) and emit the edit blocks directly; several small EDIT blocks beat prose. NOTES under 10 lines. Do not touch any `gemma4_*` file. Everything must stay backward compatible (a second pipeline imports names from `klqat_train.py`; defaults must keep today's behaviour for the 2B).

The current state of the three files is below. An independent reviewer (verified findings) asks for exactly these corrections:

## F1 — `klqat_train.py`: rebuild the optimizer after the minute-2 gate
bitsandbytes internals outside `opt.state` cannot be verified, so do not rely on `opt.state.clear()` alone. Add a small helper `rebuild_optimizer_after_gate(opt, m2, groups, lr, device, a)` (module level, importable by tests): if `m2.get("optimizer_state_discarded")` is true it returns a NEW optimizer built with the same `make_optimizer(groups, lr, device, None if a.fused < 0 else bool(a.fused), kind=a.optimizer)` after deleting the old one (`del`, `gc.collect()`, and `torch.cuda.empty_cache()` only when CUDA is in use); otherwise it returns `opt` unchanged (resume path with loaded state: the gate never stepped). Use it in `cmd_train` right after the gate record is written and the gate passed (keep every other behaviour: `gate_minute2.json` content, grads cleared, etc.).

## F2 — `minute2_gate`: enforce the weights checksum
Today `weights_checksum_unchanged` is only recorded. If it is False (compare BOTH `sum` and `abs().sum()` per tensor, exact equality) the gate must set `status = "fail"`, `reason = "weights changed by the lr=0 optimizer.step()"` (keep the existing non-finite check). Record `weights_abs_checksum_unchanged` too.

## F3 + F4 — `run_klqat.sh` after `pip install -r requirements.txt`
F3: re-run the torch assert after pip (same message style, `exit 1` on failure) so a resolver change of torch is caught before any paid work; and when `OPTIMIZER=adamw8bit`, fail (`exit 1`) unless `$OUT/env_freeze.txt` contains `bitsandbytes==0.50.2`.
F4: when `OPTIMIZER=adamw8bit`, run a boot smoke test (python heredoc) that imports `bitsandbytes`, creates a CUDA fp32 parameter with 8192 elements and a random gradient, performs ONE `bitsandbytes.optim.AdamW8bit` step with lr=1e-3, and asserts the parameter changed and is finite; on any failure print `[run] FALLO: bitsandbytes AdamW8bit no funciona en este contenedor` plus the exception and `exit 1` (BEFORE the paid model load).

## F5 — sweep return-code semantics (real bug)
`OptimizerUnavailable` makes the trainer exit with `EXIT_BAD_INPUT` (2); `klqat_probe_one` currently logs it as "OOM u otro fallo", skips larger sizes and the runner ends with `RC=0`, which can wrongly trigger the `'1 2'` fallback. Required: add a helper at the top of `run_klqat.sh` (before the `KLQAT_SOURCE_ONLY` guard): `klqat_probe_rc_is_infra <rc>` returning 0 iff rc == 2 (config/import/input error, not a memory result). In the `MICRO_SWEEP` branch, after the sweep and after writing `sweep_summary.json`, if the failed probe's rc is infra, print `[run] FALLO DE INFRAESTRUCTURA (rc=2) en micro_rows=<N>: NO es un resultado de memoria` and `exit 2`. Also add to each entry of `sweep_summary.json` the fields `gate_status`, `gate_reason` and `oom` read from `$OUT/sweep_mr<N>/gate_minute2.json` when it exists (null otherwise). A probe that fails with rc 1 (uncaught CUDA OOM during a step, as in tanda 0) or rc 3 (gate failure) stays a DATA result (runner rc 0).

## F6 — eval batch under optimizer state
Pass `--eval-batch "${MICRO_ROWS:-4}"` in `COMMON` (for the 2B, MICRO_ROWS defaults to 4, so its behaviour is unchanged), and `--eval-batch "$MR"` in the probe callback.

## Tests to add/extend in `tests/test_klqat_4b_fix.py` (same style as the existing ones)
(a) `rebuild_optimizer_after_gate`: returns a different optimizer object when `optimizer_state_discarded` is true and the same object when false/missing; after a real gate on the tiny model + rebuild, ONE `train_step` gives weights bit-identical to the same step done with a freshly built optimizer (torch AdamW on CPU; additionally `adamw8bit` only if CUDA and bitsandbytes are available, else `skipTest`). (b) F2: patch `opt.step` so it perturbs one weight; the gate must return `status == "fail"` with the reason above. (c) `klqat_probe_rc_is_infra`: true for 2, false for 0, 1, 3, 137. (d) `run_klqat.sh` text assertions: `bitsandbytes==0.50.2` appears in the smoke/freeze check, the post-pip torch assert exists (the assert text appears twice), `--eval-batch` is passed, `FALLO DE INFRAESTRUCTURA` exists, and `bash -n` passes.

## Out of scope (do NOT implement now)
Wrapping the training loop for OOM, resume optimizer-kind checks, finite `--ckpt-every`: the manager will decide those later.
