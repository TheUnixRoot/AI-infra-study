"""Qwen3.5-4B KL-QAT fix: optimizer kinds, startup audit, minute-2 gate, accumulation invariance, sweep helpers, tanda 0b.

CPU, tiny 4b-like model (v_heads != k_heads), no network. Fixtures go under b3_1_hadamard_bonsai/.tmp.
"""
import json
import math
import re
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "b3_1_hadamard_bonsai" / "artifacts" / "qat_handoff_2b_4b"
WORK = REPO / "b3_1_hadamard_bonsai" / ".tmp" / "test_klqat_4b_fix"
RUN_SH = REPO / "infra" / "scaleway-train" / "klqat" / "run_klqat.sh"
TFVARS = REPO / "infra" / "scaleway-train" / "tandas" / "klqat4b_t0b.tfvars"
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import torch  # noqa: E402

import klqat_model as M  # noqa: E402
import klqat_train as K  # noqa: E402
from klqat_tiny import TinyDims, make_tiny_gguf, make_tiny_rotated_template, tiny_ids  # noqa: E402

LOSS_KEYS = ("loss", "loss_total", "total")
KL_KEYS = ("kl", "kl_loss", "loss_kl", "kl_div")


def _pick(res, keys):
    for k in keys:
        if k in res:
            return float(res[k])
    raise AssertionError(f"none of {keys} in train_step result keys {sorted(res)}")


def _args(micro_rows=1, device="cpu"):
    return K.build_parser().parse_args([
        "train", "--teacher-gguf", "a", "--student-gguf", "b", "--data", "c", "--out", "d", "--device", device, "--dtype", "fp32",
        "--micro-rows", str(micro_rows), "--tok-s-floor", "1", "--gate-seconds", "600", "--gate-micro-steps", "1",
        "--ce-chunk", "16", "--grid", "fp16"])


class TinyBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        WORK.mkdir(parents=True, exist_ok=True)
        cls.dims = TinyDims(k_heads=2, v_heads=4)
        cls.orig = make_tiny_gguf(WORK / "t.gguf", cls.dims, 0)
        cls.rot = make_tiny_rotated_template(cls.orig, WORK / "t_rot.gguf")
        M.set_gdn_backend("torch")
        cls.lr = dict(K.DEFAULT_LR)

    def fresh(self, device="cpu"):
        student, _ = M.load_student(self.rot, "auto", "fp16", torch.float32, device)
        teacher = M.load_teacher(self.orig, "auto", torch.float32, device)
        groups = M.param_groups(student)
        return student, teacher, groups

    def opt_for(self, groups, device="cpu", kind=None):
        if kind is None:
            return K.make_optimizer(groups, self.lr, torch.device(device), False)
        return K.make_optimizer(groups, self.lr, torch.device(device), False, kind=kind)


class TestTwoSteps(TinyBase):
    def _two_steps(self, device, kind):
        student, teacher, groups = self.fresh(device)
        opt = self.opt_for(groups, device, kind)
        a = _args(2, device)
        rows = tiny_ids(self.dims.vocab, 4, 65, 3)
        dev = torch.device(device)
        for step in (1, 2):
            res = K.train_step(student, teacher, groups, opt, rows, step, 10, a, dev)
            self.assertTrue(math.isfinite(_pick(res, LOSS_KEYS)), res)
            for _g, ps in groups.items():
                for n, p in ps:
                    self.assertTrue(bool(torch.isfinite(p.detach()).all()), n)
                    if p.grad is not None:
                        self.assertTrue(bool(torch.isfinite(p.grad).all()), n)
            if step == 1:
                self.assertGreater(len(opt.state), 0, "opt.step() did not materialise optimizer state after step 1")

    def test_default_adamw_cpu(self):
        self._two_steps("cpu", None)

    def test_adamw8bit_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available: adamw8bit two-step test skipped")
        try:
            import bitsandbytes  # noqa: F401
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"bitsandbytes not importable: {e!r}")
        self._two_steps("cuda", "adamw8bit")


class TestAccumulationInvariance(TinyBase):
    def test_micro_rows_1_2_4(self):
        rows = tiny_ids(self.dims.vocab, 4, 65, 5)
        got = {}
        for mr in (1, 2, 4):
            student, teacher, groups = self.fresh()
            opt = self.opt_for(groups)
            a = _args(mr)
            a.micro_rows = mr
            res = K.train_step(student, teacher, groups, opt, rows, 1, 10, a, torch.device("cpu"))
            got[mr] = (_pick(res, LOSS_KEYS), _pick(res, KL_KEYS))
        for mr in (2, 4):
            self.assertAlmostEqual(got[1][0], got[mr][0], places=3, msg=f"loss {got}")
            self.assertAlmostEqual(got[1][1], got[mr][1], places=3, msg=f"kl {got}")


class TestStartupAudit(TinyBase):
    def test_pass(self):
        student, teacher, groups = self.fresh()
        opt = self.opt_for(groups)
        audit = K.startup_audit(student, teacher, groups, opt, "adamw_torch_fused")
        self.assertEqual(audit["status"], "pass", audit["failures"])
        self.assertEqual(audit["failures"], [])
        self.assertGreater(audit["trainable_params"], 0)
        self.assertGreater(audit["teacher_params"], 0)
        for k in ("teacher_weights", "student_master_weights", "gradients", "optimizer_state", "total_static"):
            self.assertIn(k, audit["est_gib"])

    def test_teacher_param_in_optimizer_fails(self):
        student, teacher, groups = self.fresh()
        opt = self.opt_for(groups)
        tp = next(iter(teacher.parameters()))
        opt.add_param_group({"params": [tp], "lr": 0.0, "base_lr": 0.0, "weight_decay": 0.0, "group": "injected_teacher"})
        audit = K.startup_audit(student, teacher, groups, opt, "adamw_torch_fused")
        self.assertEqual(audit["status"], "fail")
        self.assertTrue(audit["failures"])

    def test_frozen_student_param_in_optimizer_fails(self):
        student, teacher, groups = self.fresh()
        opt = self.opt_for(groups)
        _name, p = next(iter(next(iter(groups.values()))))
        p.requires_grad_(False)
        audit = K.startup_audit(student, teacher, groups, opt, "adamw_torch_fused")
        self.assertEqual(audit["status"], "fail")
        self.assertTrue(audit["failures"])


class TestMinute2Gate(TinyBase):
    def test_gate_keeps_weights_and_discards_state(self):
        student, teacher, groups = self.fresh()
        opt = self.opt_for(groups)
        ids = tiny_ids(self.dims.vocab, 2, 65, 1)
        before = {n: p.detach().clone() for _g, ps in groups.items() for n, p in ps}
        rec = K.minute2_gate(student, teacher, ids, _args(1), torch.device("cpu"), WORK / "m2.json", opt, groups)
        after = {n: p.detach() for _g, ps in groups.items() for n, p in ps}
        self.assertTrue(all(torch.equal(before[n], after[n]) for n in before))
        self.assertEqual(len(opt.state), 0)
        self.assertIs(rec["optimizer_state_resident"], True)
        self.assertIs(rec["optimizer_state_discarded"], True)
        self.assertIs(rec["weights_checksum_unchanged"], True)
        self.assertIs(rec["weights_abs_checksum_unchanged"], True)

    def test_simulated_oom_on_second_call_fails(self):
        student, teacher, groups = self.fresh()
        opt = self.opt_for(groups)
        ids = tiny_ids(self.dims.vocab, 2, 65, 1)
        orig = K.micro_fwd_bwd
        calls = {"n": 0}

        def boom(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
            return orig(*args, **kwargs)

        K.micro_fwd_bwd = boom
        try:
            rec = K.minute2_gate(student, teacher, ids, _args(1), torch.device("cpu"), WORK / "m2_oom.json", opt, groups)
        finally:
            K.micro_fwd_bwd = orig
        self.assertEqual(rec["status"], "fail")
        self.assertIs(rec["oom"], True)


class TestGateFixes(TinyBase):
    def test_rebuild_identity(self):
        _student, _teacher, groups = self.fresh()
        opt = self.opt_for(groups)
        a = _args(1)
        dev = torch.device("cpu")
        self.assertIs(K.rebuild_optimizer_after_gate(opt, {}, groups, self.lr, dev, a), opt)
        self.assertIs(K.rebuild_optimizer_after_gate(opt, {"optimizer_state_discarded": False}, groups, self.lr, dev, a), opt)
        new = K.rebuild_optimizer_after_gate(opt, {"optimizer_state_discarded": True}, groups, self.lr, dev, a)
        self.assertIsNot(new, opt)
        self.assertIsInstance(new, torch.optim.AdamW)
        self.assertEqual(len(new.state), 0)

    def _rebuild_equiv(self, device, kind):
        dev = torch.device(device)
        a = _args(2, device)
        a.optimizer = kind
        rows = tiny_ids(self.dims.vocab, 4, 65, 3)
        ids = tiny_ids(self.dims.vocab, 2, 65, 1)
        s1, t1, g1 = self.fresh(device)
        opt1 = self.opt_for(g1, device, kind)
        rec = K.minute2_gate(s1, t1, ids, a, dev, WORK / "m2_rebuild.json", opt1, g1)
        self.assertEqual(rec["status"], "pass", rec)
        self.assertIs(rec["optimizer_state_discarded"], True)
        opt1b = K.rebuild_optimizer_after_gate(opt1, rec, g1, self.lr, dev, a)
        self.assertIsNot(opt1b, opt1)
        K.train_step(s1, t1, g1, opt1b, rows, 0, 10, a, dev)
        s2, t2, g2 = self.fresh(device)
        opt2 = self.opt_for(g2, device, kind)
        K.train_step(s2, t2, g2, opt2, rows, 0, 10, a, dev)
        w1 = {n: p.detach() for _g, ps in g1.items() for n, p in ps}
        w2 = {n: p.detach() for _g, ps in g2.items() for n, p in ps}
        self.assertEqual(sorted(w1), sorted(w2))
        self.assertGreater(len(w1), 0)
        for n in w1:
            self.assertTrue(torch.equal(w1[n], w2[n]), n)

    def test_rebuild_then_step_matches_fresh_adamw_cpu(self):
        self._rebuild_equiv("cpu", "adamw_torch_fused")

    def test_rebuild_then_step_matches_fresh_adamw8bit_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available: adamw8bit rebuild test skipped")
        try:
            import bitsandbytes  # noqa: F401
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"bitsandbytes not importable: {e!r}")
        self._rebuild_equiv("cuda", "adamw8bit")

    def test_gate_fails_when_step_changes_weights(self):
        student, teacher, groups = self.fresh()
        opt = self.opt_for(groups)
        ids = tiny_ids(self.dims.vocab, 2, 65, 1)
        _name, p = next(iter(next(iter(groups.values()))))
        orig_step = opt.step

        def bad_step(*args, **kwargs):
            r = orig_step(*args, **kwargs)
            with torch.no_grad():
                p.data.view(-1)[0] += 1.0
            return r

        opt.step = bad_step
        rec = K.minute2_gate(student, teacher, ids, _args(1), torch.device("cpu"), WORK / "m2_changed.json", opt, groups)
        self.assertEqual(rec["status"], "fail", rec)
        self.assertEqual(rec["reason"], "weights changed by the lr=0 optimizer.step()")
        self.assertIs(rec["weights_checksum_unchanged"], False)


class TestMakeOptimizer(TinyBase):
    def test_default_is_torch_adamw_with_group_keys(self):
        _student, _teacher, groups = self.fresh()
        opt = self.opt_for(groups)
        self.assertIsInstance(opt, torch.optim.AdamW)
        self.assertGreater(len(opt.param_groups), 0)
        for pg in opt.param_groups:
            for k in ("params", "lr", "base_lr", "weight_decay", "group"):
                self.assertIn(k, pg)

    def test_adamw8bit_unavailable(self):
        _student, _teacher, groups = self.fresh()
        self.assertTrue(issubclass(K.OptimizerUnavailable, RuntimeError))
        with mock.patch.dict(sys.modules, {"bitsandbytes": None, "bitsandbytes.optim": None}):
            with self.assertRaises(K.OptimizerUnavailable):
                K.make_optimizer(groups, self.lr, torch.device("cpu"), False, kind="adamw8bit")

    def test_unknown_kind(self):
        _student, _teacher, groups = self.fresh()
        with self.assertRaises(ValueError):
            K.make_optimizer(groups, self.lr, torch.device("cpu"), False, kind="sgd_magic")


class _Rows:
    """Minimal stand-in for K.PackedRows (no files, no mmap)."""

    def __init__(self, vocab):
        self.vocab = vocab

    def step_rows(self, step, rows):
        return tiny_ids(self.vocab, rows, 65, 100 + step)


class TestRunSafety(TinyBase):
    def _run(self, name, exc, at_call):
        out = WORK / name
        out.mkdir(parents=True, exist_ok=True)
        for f in ("final.json", "train_log.jsonl", "pack_last.safetensors"):
            if (out / f).exists():
                (out / f).unlink()
        (out / "resume.pt").write_bytes(b"sentinel-resume")
        student, teacher, groups = self.fresh()
        opt = self.opt_for(groups)
        a = _args(1)
        a.out, a.steps, a.rows = out, 5, 2
        ctl = K.StopController(K.StopCfg(max_seconds=1e12))
        orig = K.train_step
        calls = {"n": 0}

        def boom(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == at_call:
                raise exc
            return orig(*args, **kwargs)

        def do_eval(step, kind):
            return {"kl": 1.0, "ppl": 2.0, "ood_ppl": 3.0}

        with mock.patch.object(K, "train_step", boom):
            res = K.guarded_train(a, student, teacher, groups, opt, ctl, _Rows(self.dims.vocab), do_eval,
                                  torch.device("cpu"), "fp16", 0, None, time.time())
        return out, res

    def test_exit_runtime_constant(self):
        self.assertEqual(K.EXIT_RUNTIME, 4)
        self.assertEqual((K.EXIT_OK, K.EXIT_BAD_INPUT, K.EXIT_GATE), (0, 2, 3))

    def test_oom_at_third_step(self):
        out, (decision, state, rc) = self._run("exc_oom", torch.OutOfMemoryError("CUDA out of memory (simulated)"), 3)
        self.assertEqual(rc, K.EXIT_RUNTIME)
        self.assertEqual(rc, 4)
        self.assertIsNone(decision)
        self.assertEqual(state["last_step"], 2)
        final = json.loads((out / "final.json").read_text(encoding="utf-8"))
        self.assertEqual(final["rule"], "exception")
        self.assertIs(final["oom"], True)
        self.assertEqual(final["step"], 2)
        self.assertEqual(final["exit_code"], 4)
        self.assertIs(final["done"], False)
        self.assertIn("OutOfMemoryError", final["reason"])
        self.assertIsNone(final["resume_step"])
        self.assertEqual((out / "resume.pt").read_bytes(), b"sentinel-resume")

    def test_plain_exception_at_first_step(self):
        out, (_decision, _state, rc) = self._run("exc_plain", ValueError("boom " + "x" * 1000), 1)
        self.assertEqual(rc, 4)
        final = json.loads((out / "final.json").read_text(encoding="utf-8"))
        self.assertEqual(final["rule"], "exception")
        self.assertIs(final["oom"], False)
        self.assertEqual(final["step"], 0)
        self.assertIs(final["pack_last_saved"], False)
        self.assertLessEqual(len(final["reason"]), len("ValueError: ") + 300)
        self.assertFalse((out / "pack_last.safetensors").exists())
        self.assertEqual((out / "resume.pt").read_bytes(), b"sentinel-resume")

    def test_keyboard_interrupt_not_swallowed(self):
        with self.assertRaises(KeyboardInterrupt):
            self._run("exc_kbd", KeyboardInterrupt(), 1)

    def test_resume_optimizer_kind(self):
        student, teacher, groups = self.fresh()
        opt = self.opt_for(groups)
        a = _args(2)
        K.train_step(student, teacher, groups, opt, tiny_ids(self.dims.vocab, 4, 65, 3), 0, 10, a, torch.device("cpu"))
        ctl = K.StopController(K.StopCfg())
        p = WORK / "resume_kind.pt"
        with mock.patch.object(K, "optimizer_kind", return_value="adamw8bit"):
            K.save_resume(p, student, opt, ctl, 1, {"loss_ema": 1.0})
        with self.assertRaises(ValueError):
            K.load_resume(p, student, opt, K.StopController(K.StopCfg()))
        info = K.load_resume(p, student, None, K.StopController(K.StopCfg()))        # opt None: never raises
        self.assertEqual(info["step"], 1)
        K.save_resume(p, student, opt, ctl, 1, {"loss_ema": 1.0})                   # same kind: loads
        info = K.load_resume(p, student, opt, K.StopController(K.StopCfg()))
        self.assertEqual(info["extra"]["optimizer_kind"], "adamw_torch_fused")
        self.assertEqual(info["extra"]["loss_ema"], 1.0)
        self.assertIs(info["has_opt"], True)
        legacy = WORK / "resume_legacy.pt"                                          # file without the key: old behaviour
        torch.save({"schema": 1, "model": student.state_dict(), "opt": opt.state_dict(), "step": 1, "stop": ctl.state(),
                    "extra": {"loss_ema": 1.0}}, legacy)
        with mock.patch.object(K, "optimizer_kind", return_value="adamw8bit"):
            info = K.load_resume(legacy, student, opt, K.StopController(K.StopCfg()))
        self.assertIs(info["has_opt"], True)
        lite = WORK / "resume_lite.pt"                                              # lite state: no optimizer, never raises
        K.save_resume(lite, student, None, ctl, 1, {"loss_ema": 1.0})
        with mock.patch.object(K, "optimizer_kind", return_value="adamw8bit"):
            info = K.load_resume(lite, student, opt, K.StopController(K.StopCfg()))
        self.assertIs(info["has_opt"], False)

    def test_runner_ckpt_and_rc4(self):
        text = RUN_SH.read_text(encoding="utf-8")
        self.assertIn('--ckpt-every "$CKPT_EVERY"', text)
        self.assertNotIn("--ckpt-every 1000000", text)
        self.assertIn('if [ "$PHASE" != "gate" ] && [ "$SIZE" = "4b" ]; then CKPT_EVERY="${CKPT_EVERY:-100}"; '
                      'else CKPT_EVERY="${CKPT_EVERY:-1000000}"; fi', text)
        self.assertIn("no es un entero positivo", text)
        self.assertLess(text.index('CKPT_EVERY="${CKPT_EVERY:-100}"'), text.index('--ckpt-every "$CKPT_EVERY"'))
        self.assertIn("[run] el entrenador termino con rc=4 (excepcion/OOM): ver final.json", text)
        self.assertLess(text.index("el entrenador termino con rc=4"), text.index('mv "$OUT/resume.pt"'))
        self.assertIn("exit $RC", text)
        bash = shutil.which("bash")
        if not bash:
            return
        try:
            p = subprocess.run([bash, "-n", RUN_SH.as_posix()], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return
        if p.returncode != 0 and "No such file" in p.stderr:
            return
        self.assertEqual(p.returncode, 0, p.stderr)


class TestSweepHelpers(unittest.TestCase):
    def _bash(self, script):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        full = 'KLQAT_SOURCE_ONLY=1 source "$1" || exit 97; type klqat_run_sweep >/dev/null 2>&1 || exit 98; ' + script
        try:
            p = subprocess.run([bash, "-c", full, "_", RUN_SH.as_posix()], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            self.skipTest(f"bash could not run: {e!r}")
        if p.returncode in (97, 98):
            self.skipTest(f"this bash cannot source {RUN_SH.as_posix()} (rc={p.returncode}): {p.stderr[:200]}")
        return p

    def test_order_ascending_dedup(self):
        p = self._bash('klqat_sweep_order "16 4 8 4"')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.split(), ["4", "8", "16"])

    def test_stops_after_first_failure(self):
        p = self._bash('cb() { echo "CALL=$1"; [ "$1" != 4 ]; }; klqat_run_sweep "16 4 8 4" cb; echo "RC=$?"; '
                       'echo "SKIPPED=$KLQAT_SWEEP_SKIPPED"; echo "FAILED=$KLQAT_SWEEP_FAILED"; echo "RESULTS=$KLQAT_SWEEP_RESULTS"')
        lines = p.stdout.splitlines()
        self.assertEqual([ln for ln in lines if ln.startswith("CALL=")], ["CALL=4"], p.stdout)
        rc = [ln for ln in lines if ln.startswith("RC=")]
        self.assertEqual(len(rc), 1, p.stdout)
        self.assertNotEqual(rc[0], "RC=0")
        self.assertIn("SKIPPED=8 16", lines)
        self.assertIn("FAILED=4", lines)
        self.assertIn("RESULTS=4:1", lines)

    def test_all_pass(self):
        p = self._bash('cb() { echo "CALL=$1"; return 0; }; klqat_run_sweep "8 2 4" cb; echo "RC=$?"; echo "SKIPPED=[$KLQAT_SWEEP_SKIPPED]"')
        lines = p.stdout.splitlines()
        self.assertEqual([ln for ln in lines if ln.startswith("CALL=")], ["CALL=2", "CALL=4", "CALL=8"], p.stdout)
        self.assertIn("RC=0", lines)
        self.assertIn("SKIPPED=[]", lines)

    def test_invalid_lists_rejected(self):
        for bad in ("4 x", "0"):
            p = self._bash(f'klqat_sweep_order "{bad}"; echo "RC=$?"')
            self.assertNotIn("RC=0", p.stdout.splitlines(), (bad, p.stdout))
            p = self._bash(f'cb() {{ echo "CALL=$1"; }}; klqat_run_sweep "{bad}" cb; echo "RC=$?"')
            self.assertNotIn("RC=0", p.stdout.splitlines(), (bad, p.stdout))
            self.assertNotIn("CALL=", p.stdout, (bad, p.stdout))


    def test_probe_rc_is_infra(self):
        p = self._bash('for rc in 2 0 1 3 137; do if klqat_probe_rc_is_infra "$rc"; then echo "INFRA=$rc"; else echo "DATA=$rc"; fi; done')
        self.assertEqual(p.stdout.split(), ["INFRA=2", "DATA=0", "DATA=1", "DATA=3", "DATA=137"], p.stdout + p.stderr)


class TestRunnerAndTanda(unittest.TestCase):
    def test_runner_passes_optimizer_and_probe(self):
        text = RUN_SH.read_text(encoding="utf-8")
        self.assertIn('--optimizer "$OPTIMIZER"', text)
        self.assertIn('klqat_run_sweep "$MICRO_SWEEP" klqat_probe_one', text)
        self.assertIn("sweep_summary.json", text)
        self.assertIn('rm -f "$SW"/pack_*.safetensors "$SW"/resume.pt', text)
        self.assertNotIn("for MR in $MICRO_SWEEP", text)
        self.assertGreaterEqual(text.count("--probe "), 2)

    def test_runner_round3_checks(self):
        text = RUN_SH.read_text(encoding="utf-8")
        self.assertIn('grep -qxF "bitsandbytes==0.50.2" "$OUT/env_freeze.txt"', text)
        self.assertIn("bitsandbytes AdamW8bit no funciona en este contenedor", text)
        self.assertIn("AdamW8bit([p], lr=1e-3", text)
        self.assertEqual(text.count('assert torch.__version__ == "2.14.1+cu126"'), 2)
        self.assertLess(text.index("pip install -q -r requirements.txt"), text.rindex('assert torch.__version__ == "2.14.1+cu126"'))
        self.assertIn('--eval-batch "${MICRO_ROWS:-4}"', text)
        self.assertIn('--eval-batch "$MR"', text)
        self.assertIn("FALLO DE INFRAESTRUCTURA", text)
        self.assertIn("klqat_probe_rc_is_infra()", text)
        self.assertLess(text.index("klqat_probe_rc_is_infra()"), text.index("KLQAT_SOURCE_ONLY:-0"))
        for k in ("gate_status", "gate_reason", "oom"):
            self.assertIn(k, text)

    def test_runner_bash_syntax(self):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        try:
            p = subprocess.run([bash, "-n", RUN_SH.as_posix()], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            self.skipTest(f"bash could not run: {e!r}")
        if p.returncode != 0 and "No such file" in p.stderr:
            self.skipTest(f"this bash cannot read {RUN_SH.as_posix()}: {p.stderr[:200]}")
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_tfvars_t0b(self):
        text = TFVARS.read_text(encoding="utf-8")

        def num(name):
            m = re.search(rf"^{name}\s*=\s*([0-9.]+)", text, re.M)
            self.assertIsNotNone(m, name)
            return float(m.group(1))

        worst = 2.8665 / 60.0 * (num("max_minutes") + num("boot_overhead_minutes"))
        self.assertLessEqual(worst, num("max_eur"))
        self.assertEqual(num("max_minutes"), 30)
        self.assertEqual(num("max_eur"), 2.0)
        self.assertIn("MICRO_SWEEP='2 4 8'", text)
        self.assertIn("MICRO_ROWS=2 ", text)
        self.assertIn("# model_size = 4b", text)
        self.assertIn("# keep_bucket = true", text)
        self.assertIn('tanda                       = "klqat4b"', text)
        self.assertIn('bundle_dir                  = "./bundle_klqat"', text)

    def test_requirements_pin(self):
        req = (REPO / "infra" / "scaleway-train" / "klqat" / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("bitsandbytes==0.50.2", req)


if __name__ == "__main__":
    unittest.main()
