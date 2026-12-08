"""Entrenador KL-QAT de Gemma 4 (Fase B) sobre el GGUF SINTETICO diminuto, en CPU y en segundos. Propiedades del codigo (checkpoint, reanudacion, gates,
guardas de entrada), NO cifras de calidad: los pesos son aleatorios y no se entrena ningun modelo real."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "b3_2_gemma4_edge"))

import gemma4_klqat_train as T  # noqa: E402
from gemma4_export import check_pack_matches_original, export_rotated_gguf, load_pack, pack_effective, student_pack  # noqa: E402
from gemma4_ref import Gemma4Ref  # noqa: E402
from gemma4_student import Gemma4Student, hidden_states_fn, read_signs  # noqa: E402
from gemma4_tiny import V, make_tiny_workspace  # noqa: E402
from gguf_io import is_gemma4_decoder_linear  # noqa: E402

LEN = 41            # 40 entradas > ventana SWA (16)
DEVICE = os.environ.get("GEMMA_TEST_DEVICE", "cpu")      # cpu por defecto; el preflight puede ejecutar los mismos tests en CUDA local


def tmp_root() -> Path:
    p = ROOT / "b3_2_gemma4_edge" / ".tmp"
    return p if p.exists() else Path(tempfile.gettempdir())


class TestGemma4KlqatTrainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(dir=str(tmp_root())))
        ws = make_tiny_workspace(cls.tmp)
        cls.orig, cls.warm, cls.data, cls.signs, cls.sha = ws["orig"], ws["warm"], ws["data"], ws["signs"], ws["signs_sha"]
        cls.ids = torch.from_numpy(ws["ids"]).long()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def args(self, *extra, out: Path):
        return ["train", "--teacher-gguf", str(self.orig), "--student-gguf", str(self.warm), "--data", str(self.data), "--out", str(out), "--device", DEVICE,
                "--steps", "4", "--rows", "2", "--micro-rows", "1", "--eval-every", "2", "--full-eval-every", "2", "--ckpt-every", "2", "--warmup", "1",
                "--tok-s-floor", "1", "--gate-seconds", "600", "--ce-chunk", "16", "--eval-batch", "2", "--light-rows", "2", "--ood-score-from", "8",
                "--success-kl-ratio", "0.0", *extra]

    def student(self, device="cpu"):
        return T.build_student(self.orig, self.warm, device, "fp16")

    def test_warm_start_is_idempotent_under_the_ste(self):
        st = self.student()
        s = T.warm_start_stats(st)
        self.assertEqual(s["tensors"], len(st.latents))
        self.assertLess(s["max_rel_err"], 1e-6)                             # STE(latente) == latente: el warm start ya esta sobre los niveles

    def test_fp16_latents_are_exact_for_a_ternary_warm_start_and_bf16_is_refused(self):
        from gemma4_student import read_block
        s32 = self.student()
        s16 = Gemma4Student(self.orig, T.LazyRot(self.warm), read_signs(self.warm), "cpu", grid="fp16", block=read_block(self.warm), quant=True,
                            latent_dtype=torch.float16)
        self.assertEqual(next(iter(s16.latents.values())).dtype, torch.float16)
        with torch.no_grad():
            a = s32.hidden_states(self.ids[:, :-1])
            b = s16.hidden_states(self.ids[:, :-1])
        self.assertEqual(float((a - b).abs().max()), 0.0)                      # el warm start cabe EXACTO en fp16: misma salida bit a bit
        with self.assertRaises(NotImplementedError):
            Gemma4Student(self.orig, T.LazyRot(self.warm), read_signs(self.warm), "cpu", latent_dtype=torch.bfloat16)

    def test_checkpoint_per_layer_gives_the_same_forward_and_gradients(self):
        st = self.student()
        r = T.check_ckpt_equivalence(st, self.ids)
        self.assertEqual(r["status"], "pass", r)
        self.assertEqual(r["no_grad"], [])                                   # incluidos los donantes del KV compartido

    def test_gate0_passes_on_cpu(self):
        out = self.tmp / "g0"
        self.assertEqual(T.main(["gate0", "--out", str(out)]), 0)
        recs = json.loads((out / "gate0.json").read_text(encoding="utf-8"))
        self.assertEqual({r["check"] for r in recs}, {"env", "ckpt_equivalence", "fwd_bwd", "learning_signal", "ste_exact"})
        self.assertTrue(all(r["status"] == "pass" for r in recs), recs)

    def test_eval_terms_matches_the_naive_full_logit_computation(self):
        torch.manual_seed(0)
        hs, ht = torch.randn(23, 16), torch.randn(23, 16)
        Ws, Wt = torch.randn(40, 16), torch.randn(40, 16)
        y = torch.randint(0, 40, (23,))
        y[:5] = -100
        cap = 30.0
        got = T.eval_terms(hs, Ws, ht, Wt, y, 7, cap)
        ls, lt = torch.tanh(hs @ Ws.T / cap) * cap, torch.tanh(ht @ Wt.T / cap) * cap
        lps, lpt = ls.log_softmax(-1), lt.log_softmax(-1)
        m = (y != -100).float()
        self.assertEqual(got["n"], 18)
        self.assertAlmostEqual(got["nll"], float(torch.nn.functional.cross_entropy(ls, y, reduction="sum", ignore_index=-100)), places=3)
        self.assertAlmostEqual(got["kl_t_s"], float(((lpt.exp() * (lpt - lps)).sum(-1) * m).sum()), places=3)
        self.assertAlmostEqual(got["kl_s_t"], float(((lps.exp() * (lps - lpt)).sum(-1) * m).sum()), places=3)

    def test_eval_of_the_student_against_itself_has_zero_kl(self):
        st = self.student()
        r = T.eval_split(st, st, self.ids, 2, 16)["all"]
        self.assertAlmostEqual(r["kl_t_s"], 0.0, places=6)
        self.assertGreater(r["ppl"], 1.0)

    @unittest.skipIf(DEVICE != "cpu", "la igualdad bit a bit de 2+2 vs 4 pasos solo se afirma en CPU (en CUDA hay reducciones no deterministas)")
    def test_end_to_end_and_resume_is_bit_exact(self):
        a_out, b_out = self.tmp / "run_a", self.tmp / "run_b"
        self.assertEqual(T.main(self.args(out=a_out)), 0)
        fa = json.loads((a_out / "final.json").read_text(encoding="utf-8"))
        self.assertEqual((fa["rule"], fa["step"], fa["done"]), ("completed", 4, True))
        self.assertEqual(len((a_out / "train_log.jsonl").read_text(encoding="utf-8").splitlines()), 4)
        # microtanda de 2 pasos + reanudacion
        self.assertEqual(T.main(self.args("--max-steps-this-run", "2", out=b_out)), 0)
        fb = json.loads((b_out / "final.json").read_text(encoding="utf-8"))
        self.assertEqual((fb["rule"], fb["step"], fb["done"]), ("tanda_end", 2, False))
        self.assertFalse((b_out / "pack_last.safetensors").exists())          # una microtanda no exporta
        self.assertEqual(T.main(self.args("--resume-from", str(b_out / "resume.pt"), out=b_out)), 0)
        fb = json.loads((b_out / "final.json").read_text(encoding="utf-8"))
        self.assertEqual((fb["rule"], fb["step"], fb["done"]), ("completed", 4, True))
        pa, ma = load_pack(a_out / "pack_last.safetensors")
        pb, mb = load_pack(b_out / "pack_last.safetensors")
        self.assertEqual(set(pa), set(pb))
        for k in pa:
            np.testing.assert_array_equal(pa[k], pb[k], err_msg=k)           # 2+2 pasos == 4 pasos, bit a bit (estado de Adam incluido)
        self.assertEqual(ma["signs_sha256"], self.sha)
        self.assertEqual(ma["step"], "4")
        self.assertEqual(len(check_pack_matches_original(pa, ma, self.orig)), len(pa) // 2)   # cubre los lineales del original, mismas formas
        plan = json.loads((a_out / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["signs_sha256"], self.sha)
        self.assertEqual(plan["protected_source"], "F16 (sin round-trip Q6_K)")
        self.assertLess(plan["warm_start"]["max_rel_err"], 1e-6)

    def test_training_actually_moves_the_weights(self):
        out = self.tmp / "run_move"
        self.assertEqual(T.main(self.args("--lr-latent", "0.02", "--lr-scales", "0.01", out=out)), 0)
        pk, _ = load_pack(out / "pack_last.safetensors")
        st = self.student()
        base = student_pack(st)
        changed = sum(int((pk[k] != base[k]).any()) for k in base)
        self.assertGreater(changed, 0)

    def test_resume_refuses_another_rotation_basis_or_missing_tensors(self):
        st = self.student()
        groups = T.param_groups(st)
        opt = T.make_optimizer(groups, T.DEFAULT_LR, torch.device("cpu"), fused=False)
        ctl = T.StopController(T.StopCfg())
        p = self.tmp / "r.pt"
        T.save_resume(p, st, opt, ctl, 3, {"loss_ema": 1.0})
        rng = np.random.default_rng(99)
        other = {w: rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=w) for w in (512, 1024)}
        rot = Gemma4Ref(self.warm)
        st2 = Gemma4Student(self.orig, {n: rot.w(n).numpy() for n in rot.tinfo if is_gemma4_decoder_linear(n)}, other, quant=True)
        opt2 = T.make_optimizer(T.param_groups(st2), T.DEFAULT_LR, torch.device("cpu"), fused=False)
        with self.assertRaises(ValueError):
            T.load_resume(p, st2, opt2, T.StopController(T.StopCfg()))
        st3 = self.student()
        opt3 = T.make_optimizer(T.param_groups(st3), T.DEFAULT_LR, torch.device("cpu"), fused=False)
        info = T.load_resume(p, st3, opt3, T.StopController(T.StopCfg()))        # la misma base si carga
        self.assertEqual((info["step"], info["has_opt"]), (3, True))

    def test_bad_inputs_exit_with_code_2(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        a = self.args(out=self.tmp / "o1")
        a[a.index("--data") + 1] = str(empty)
        self.assertEqual(T.main(a), 2)
        bad = self.tmp / "bad_data"
        bad.mkdir()
        for n in ("train", "heldout", "ood"):
            np.save(bad / f"{n}_ids.npy", np.full((4, LEN), V + 5, dtype=np.int32))      # ids fuera del vocabulario
        a = self.args(out=self.tmp / "o2")
        a[a.index("--data") + 1] = str(bad)
        self.assertEqual(T.main(a), 2)

    def test_data_guard_scans_every_train_row_and_checks_lengths_and_domains(self):
        ok = np.zeros((10, LEN), dtype=np.int32)
        held, ood = torch.zeros(4, LEN, dtype=torch.long), torch.zeros(4, LEN, dtype=torch.long)
        self.assertIsNone(T.check_data(ok, held, ood, V, 8, None))
        late = ok.copy()
        late[9, 5] = V                                                         # ultimo trozo: un muestreo de las primeras filas no lo veria
        self.assertIn("fuera de", T.check_data(late, held, ood, V, 8, None, chunk=3))
        neg = ok.copy()
        neg[7, 0] = -1
        self.assertIn("fuera de", T.check_data(neg, held, ood, V, 8, None, chunk=3))
        self.assertIn("OOD", T.check_data(ok, held, ood, V, LEN, None))        # ninguna posicion puntuable
        self.assertIn("dominios", T.check_data(ok, held, ood, V, 8, ["a", "b"]))
        self.assertIn("matrices", T.check_data(ok[:, :2], held, ood, V, 8, None))

    def test_resume_from_a_different_schedule_is_refused(self):
        out = self.tmp / "run_fp"
        self.assertEqual(T.main(self.args("--max-steps-this-run", "2", out=out)), 0)
        bad = self.args("--resume-from", str(out / "resume.pt"), out=out)
        bad[bad.index("--steps") + 1] = "6"                                    # otro calendario: el coseno y el muestreo ya no coinciden
        self.assertEqual(T.main(bad), 2)

    def test_minute2_gate_measures_adam_state_without_touching_weights_or_state(self):
        st = self.student()
        teacher = Gemma4Ref(self.orig)
        T.make_resident(st), T.make_resident(teacher)
        groups = T.param_groups(st)
        opt = T.make_optimizer(groups, T.DEFAULT_LR, torch.device("cpu"), fused=False)
        ns = T.build_parser().parse_args(["train", "--teacher-gguf", "a", "--student-gguf", "b", "--data", "c", "--out", "d", "--device", "cpu",
                                          "--tok-s-floor", "1", "--ce-chunk", "16", "--micro-rows", "1", "--gate-micro-steps", "1"])
        before = {n: p.detach().clone() for n, p in st.latents.items()}
        sc_before = {n: p.detach().clone() for n, p in st.scales.items()}
        rec = T.minute2_gate(st, teacher, np.load(self.data / "train_ids.npy")[:1], ns, torch.device("cpu"), self.tmp / "m2.json", opt, groups)
        self.assertEqual(rec["status"], "pass", rec)
        self.assertTrue(rec.get("adam_state_measured"))
        self.assertEqual(len(opt.state), 0)                                    # el estado de Adam se descarta: la corrida real arranca a cero
        for n, p in st.latents.items():
            self.assertTrue(torch.equal(p, before[n]), n)
        for n, p in st.scales.items():
            self.assertTrue(torch.equal(p, sc_before[n]), n)
        self.assertTrue(all(p.grad is None for p in st.parameters()))

    def test_probe_mode_measures_without_evaluating_step0_or_saving_state(self):
        out = self.tmp / "run_probe"
        self.assertEqual(T.main(self.args("--probe", "--max-steps-this-run", "2", "--eval-every", "1000000", "--full-eval-every", "1000000", "--ckpt-every", "1000000", out=out)), 0)
        fin = json.loads((out / "final.json").read_text(encoding="utf-8"))
        self.assertEqual((fin["rule"], fin["step"]), ("tanda_end", 2))
        self.assertFalse((out / "resume.pt").exists())                          # una sonda no deja 7 GiB de estado en el disco de la VM
        self.assertFalse((out / "pack_last.safetensors").exists())
        self.assertFalse((out / "evals.jsonl").exists())                        # y no gasta minutos en la evaluacion completa del paso 0
        self.assertEqual(len((out / "train_log.jsonl").read_text(encoding="utf-8").splitlines()), 2)
        self.assertTrue((out / "gate_minute2.json").exists())

    def test_divergence_keeps_the_last_good_resume_and_exports_nothing(self):
        out = self.tmp / "run_div"
        orig = T.StopController.on_step

        def diverge_at_3(self_, step, loss, gn=None):
            from klqat_train import Decision
            return Decision("divergence", "forzada por el test") if step == 3 else orig(self_, step, loss, gn)

        T.StopController.on_step = diverge_at_3
        try:
            self.assertEqual(T.main(self.args(out=out)), 0)
        finally:
            T.StopController.on_step = orig
        fin = json.loads((out / "final.json").read_text(encoding="utf-8"))
        self.assertEqual((fin["rule"], fin["step"]), ("divergence", 3))
        sd = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
        self.assertEqual(sd["step"], 2)                                        # el periodico del paso 2, no los pesos del paso 3
        self.assertFalse((out / "pack_last.safetensors").exists())

    def test_streaming_fp16_export_is_byte_identical_to_the_classic_export(self):
        import hashlib
        from gemma4_export import export_rotated_gguf, export_rotated_gguf_streaming, leak_check, pack_effective, student_pack
        st = self.student()
        pack = student_pack(st)
        names = sorted(st.latents)
        eff = pack_effective(pack, names)
        classic = self.tmp / "classic.gguf"
        export_rotated_gguf(eff, self.orig, classic, 7, None, self.tmp / "ex_c", expected_signs_sha=self.sha)
        streamed = self.tmp / "streamed.gguf"
        info, chk = export_rotated_gguf_streaming(pack, names, self.orig, streamed, 7, None, self.tmp / "ex_s", expected_signs_sha=self.sha)
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        self.assertEqual(sha(classic), sha(streamed))                          # mismo GGUF bit a bit con la mitad de temporales
        self.assertEqual(chk["tensors"], len(names))
        self.assertTrue(chk["zero_leak"])
        self.assertEqual(chk["groups"], leak_check(eff)["groups"])
        self.assertEqual(list((self.tmp / "ex_s").glob("*.npy")), [])           # y no deja temporales

    def test_streaming_export_refuses_another_rotation_basis(self):
        from gemma4_export import export_rotated_gguf_streaming, student_pack
        st = self.student()
        with self.assertRaises(SystemExit):
            export_rotated_gguf_streaming(student_pack(st), sorted(st.latents), self.orig, self.tmp / "bad_s.gguf", 8, None, self.tmp / "ex_bad", expected_signs_sha=self.sha)
        self.assertFalse((self.tmp / "bad_s.gguf").exists())

    def test_autocast_bf16_is_close_to_fp32_on_the_tiny_model(self):
        st = self.student()
        teacher = Gemma4Ref(self.orig)
        T.make_resident(st), T.make_resident(teacher)
        ns = T.build_parser().parse_args(["gate0", "--out", "x"])
        ns.grad_ckpt = True
        vals = {}
        for mode in ("none", "bf16"):
            ns.autocast = mode
            for p in st.parameters():
                p.grad = None
            vals[mode] = T.micro_fwd_bwd(st, teacher, self.ids, ns)[0]
        self.assertLess(abs(vals["bf16"] - vals["none"]) / abs(vals["none"]), 0.1, vals)

    def test_estimate_reports_real_shapes_of_the_gguf(self):
        e = T.estimate(self.orig, micro_rows=1, seq=32, ce_chunk=16)
        n = sum(1 for t in Gemma4Ref(self.orig).tinfo if is_gemma4_decoder_linear(t))
        self.assertEqual(e["decoder_linear_tensors"], n)
        self.assertGreater(e["vram_gib"]["total_with_15pct_fragmentation"], e["vram_gib"]["total_before_fragmentation"])
        self.assertTrue(e["status"].startswith("ESTIMACION"))

    def test_donor_kv_is_the_only_cross_layer_state_in_the_checkpointed_forward(self):
        """Con KV compartido, `hidden_states_fn(ckpt=True)` no deja entradas de capas no donantes en el dict del llamador."""
        st = self.student()
        kv = {}
        h = hidden_states_fn(st, self.ids[:, :-1], kv, ckpt=True)
        self.assertTrue(h.requires_grad)
        self.assertEqual(sorted(kv), [2, 3])                                    # donantes del sintetico (capas 4-5 leen de 2 y 3)


if __name__ == "__main__":
    unittest.main()
