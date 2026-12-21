"""Tests offline de infra/modal-train (presupuesto, jobs, preflight). No importan `modal` ni lanzan nada."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MT = REPO / "infra" / "modal-train"
if str(MT) not in sys.path:
    sys.path.insert(0, str(MT))

import modal_budget as B  # noqa: E402


class TestJobs(unittest.TestCase):
    def test_all_jobs_well_formed(self):
        names = sorted(p.stem for p in (MT / "jobs").glob("*.json"))
        self.assertIn("m0_smoke", names)
        for n in names:
            j = B.load_job(n)
            self.assertEqual(j["name"], n)
            self.assertIn(j["gpu"], B.RATE_USD_H)
            self.assertLessEqual(B.worst_case_usd(j), j["max_usd"], n)

    def test_only_ready_jobs_validate(self):
        self.assertEqual(B.validate_job(B.load_job("m0_smoke")), [])
        self.assertTrue(any("template" in e for e in B.validate_job(B.load_job("heal_1c"))))

    def test_training_job_needs_gate0_and_resume(self):
        j = dict(B.load_job("m0_smoke"), trains=True)
        errs = B.validate_job(j)
        self.assertTrue(any("gate0_local" in e for e in errs) and any("resume_test_local" in e for e in errs))

    def test_0plus_is_h200_bf16(self):
        j = B.load_job("lora35_0plus")
        self.assertEqual(j["gpu"], "H200")
        self.assertIn("BF16", j["purpose"])


class TestBudget(unittest.TestCase):
    def test_worst_case(self):
        self.assertEqual(B.worst_case_usd({"gpu": "H100", "max_minutes": 60}), 4.29)

    def test_monthly_credit(self):
        with tempfile.TemporaryDirectory() as d:
            led = Path(d) / "ledger.jsonl"
            job = {"gpu": "H200", "max_minutes": 120}                      # 9,98 $
            self.assertEqual(B.credit_check(job, "2027-01", led), [])
            for _ in range(3):
                B.ledger_append({"month": "2027-01", "worst_case_usd": 7.5}, led)
            self.assertTrue(B.credit_check(job, "2027-01", led))          # 22,5 + 9,98 > 28
            B.ledger_append({"month": "2027-01", "worst_case_usd": 10.0, "actual_usd": 1.0}, led)
            self.assertAlmostEqual(B.committed_usd("2027-01", led), 23.5)  # cuenta el gasto real, no el peor caso
            self.assertTrue(B.credit_check({"gpu": "L40S", "max_minutes": 180}, "2027-01", led))  # 23,5 + 5,97 = 29,47 > tope 28
            self.assertEqual(B.credit_check(job, "2027-02", led), [])      # el crédito es mensual


class TestReserveAndLedgerB(unittest.TestCase):
    def test_experiments_limit_reserves_serving(self):
        self.assertEqual(B.experiments_limit_usd("2027-01"), B.effective_limit_usd() - B.SERVING_RESERVE_USD)   # enero: vuelve a 8 $
        self.assertEqual(B.experiments_limit_usd("2026-12"), B.effective_limit_usd() - 3.0)               # excepción solo de diciembre

    def test_credit_check_sums_both_ledgers(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
            B.ledger_append({"month": "2027-01", "actual_usd": 5.0}, a)
            b.write_text(json.dumps({"ts_utc": "2027-01-03T10:00:00+00:00", "est_usd": 6.0}) + "\n", encoding="utf-8")
            self.assertAlmostEqual(B.committed_all_usd("2027-01", a, b), 11.0)
            job = {"gpu": "H200", "max_minutes": 120}                       # 9,98 $: 11 + 9,98 > 20
            self.assertFalse(B.credit_check(job, "2027-01", a, b) == [])
            self.assertEqual(B.credit_check(job, "2027-02", a, b), [])      # otro mes


class TestPreflight(unittest.TestCase):
    def test_bundle_sha_and_match(self):
        sha = B.bundle_sha()
        self.assertEqual(sha, B.bundle_sha())
        job = B.load_job("m0_smoke")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ok.json"
            self.assertTrue(B.preflight_matches(job, p))
            p.write_text(json.dumps({"job": "m0_smoke", "bundle_sha": sha}))
            self.assertEqual(B.preflight_matches(job, p), [])
            p.write_text(json.dumps({"job": "heal_1c", "bundle_sha": "x"}))
            self.assertEqual(len(B.preflight_matches(job, p)), 2)


if __name__ == "__main__":
    unittest.main()


class TestContainerImport(unittest.TestCase):
    """Incidente M0 (2026-12-16): en el contenedor modal_app.py vive en /root/ y no hay repo detrás."""

    def test_imports_outside_repo(self):
        try:
            import modal  # noqa: F401
        except ImportError:
            self.skipTest("modal no instalado")
        import shutil
        import subprocess
        src = Path(__file__).resolve().parents[1] / "infra" / "modal-train" / "modal_app.py"
        with tempfile.TemporaryDirectory() as t:
            shutil.copy(src, Path(t) / "modal_app.py")
            r = subprocess.run([sys.executable, "-c", "import modal_app"], cwd=t, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])


class TestS0Probe(unittest.TestCase):
    def test_selftest(self):
        try:
            import safetensors  # noqa: F401
        except ImportError:
            self.skipTest("safetensors no instalado")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infra" / "modal-train"))
        import s0_probe
        self.assertEqual(s0_probe.selftest(), 0)


class TestVerifyServed(unittest.TestCase):
    def test_selftest(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infra" / "modal-train"))
        import verify_served
        self.assertEqual(verify_served.selftest(), 0)


class TestNewModalHarnesses(unittest.TestCase):
    def test_gen_eval_and_synth_qa_selftests(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infra" / "modal-train"))
        import gen_eval
        import synth_qa
        self.assertEqual(gen_eval.selftest(), 0)
        self.assertEqual(synth_qa.selftest(), 0)

    def test_cpu_surgery_selftest(self):
        try:
            import safetensors  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch/safetensors no instalado")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infra" / "modal-train"))
        import cpu_surgery
        self.assertEqual(cpu_surgery.selftest(), 0)

    def test_cpu_surgery_with_option_a_plan_and_gen_eval_suites(self):
        try:
            import numpy as np
            import torch
            from safetensors import safe_open
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("torch/safetensors/numpy no instalado")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infra" / "modal-train"))
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "b3_5_qwen4_ladder"))
        import cpu_surgery
        import gen_eval
        from ladder import surgery_plan

        # Test filter_pack_suites
        items = [{"id": "1", "suite": "humaneval"}, {"id": "2", "suite": "headqa_es"}, {"id": "3", "suite": "mbpp"}]
        sub = gen_eval.filter_pack_suites(items, "humaneval,mbpp")
        self.assertEqual([x["id"] for x in sub], ["1", "3"])

        # Test materialize_served con surgery_plan (keep + scales + fusion + gate_scales)
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            src, out = t / "src", t / "out"
            src.mkdir()
            base = 101
            padded = cpu_surgery.table_size(base)["rows_padded"]
            ple_bin = t / "ple.bin"
            ple_bin.write_bytes(bytes(padded * 128 * 2))
            sd = {
                "model.language_model.embed_tokens.weight": torch.randn(16, 8, dtype=torch.bfloat16),
                "lm_head.weight": torch.randn(16, 8, dtype=torch.bfloat16),
                "model.language_model.layers.0.mlp.gate.weight": torch.randn(8, 8, dtype=torch.bfloat16),
                "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.randn(8, 12, 8, dtype=torch.bfloat16),
                "model.language_model.layers.0.mlp.experts.down_proj": torch.randn(8, 8, 6, dtype=torch.bfloat16),
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.zeros(16, 128, dtype=torch.bfloat16),
            }
            save_file(sd, str(src / "model-00001-of-00001.safetensors"))
            (src / "config.json").write_text(json.dumps({
                "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
                "text_config": {"vocab_size": 16, "ngram_size": 3, "seed": 1234, "num_experts": 8, "num_hidden_layers": 1},
            }), encoding="utf-8")
            keep = np.array([[0, 2, 4, 6]], dtype=np.int64)
            scales = np.array([[1.25, 1.0, 0.75, 1.0]], dtype=np.float32)
            gs = np.array([[1.1, 1.0, 0.9, 1.0]], dtype=np.float32)
            perm = np.array([5, 4, 3, 2, 1, 0], dtype=np.uint16)
            clusters = [[{"pivot_pos": 0, "pivot_expert": 0, "w_i": 0.6, "members": [{"drop_expert": 1, "cos": 0.9, "w_j": 0.4, "perm": perm}]}]]
            surgery_plan.save_surgery_plan(t / "plan.npz", t / "plan.json", keep, scales, gs, clusters, {"variant": "test"})
            pl = surgery_plan.load_surgery_plan(t / "plan.npz")
            rep = cpu_surgery.materialize_served(src, keep.tolist(), ple_bin, base, out, max_shard_bytes=1 << 20, surgery_plan=pl)
            self.assertEqual(rep["k"], 4)
            wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
            g_exp, gu_exp, dn_exp = surgery_plan.apply_plan_to_layer_tensors(
                0,
                sd["model.language_model.layers.0.mlp.gate.weight"],
                sd["model.language_model.layers.0.mlp.experts.gate_up_proj"],
                sd["model.language_model.layers.0.mlp.experts.down_proj"],
                pl,
            )
            with safe_open(str(out / wm["model.language_model.layers.0.mlp.experts.down_proj"]), "pt") as f:
                dn_got = f.get_tensor("model.language_model.layers.0.mlp.experts.down_proj").clone()
            with safe_open(str(out / wm["model.language_model.layers.0.mlp.experts.gate_up_proj"]), "pt") as f:
                gu_got = f.get_tensor("model.language_model.layers.0.mlp.experts.gate_up_proj").clone()
            with safe_open(str(out / wm["model.language_model.layers.0.mlp.gate.weight"]), "pt") as f:
                g_got = f.get_tensor("model.language_model.layers.0.mlp.gate.weight").clone()
            self.assertTrue(torch.equal(dn_got, dn_exp))
            self.assertTrue(torch.equal(gu_got, gu_exp))
            self.assertTrue(torch.equal(g_got, g_exp))


class TestControl4B(unittest.TestCase):
    def test_selftest_and_job_spec(self):
        import subprocess
        r = subprocess.run([sys.executable, str(MT / "b4_ctl_4b.py"), "--selftest"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        j = B.load_job("b4_ctl_4b")
        self.assertEqual((j["gpu"], j["engine"], j["trains"]), ("L4", "llamacpp", False))
        for rev in j["sources"]["revisions"].values():
            self.assertRegex(rev, r"^[0-9a-f]{40}$")                       # revisión completa, nunca un prefijo
        for sha in j["sources"]["sha256"].values():
            self.assertRegex(sha, r"^[0-9a-f]{64}$")
        self.assertEqual(len(j["sources"]["sha256"]), 8)


class TestPanelTotal(unittest.TestCase):
    def test_panel_total_replaces_pending_entries(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
            rows = [{"month": "2026-12", "job": "x", "worst_case_usd": 5.0},
                    {"month": "2026-12", "job": "panel_total", "actual_usd": 10.0, "noted": "2026-12-21"},
                    {"month": "2026-12", "job": "y", "worst_case_usd": 0.9}]
            a.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            b.write_text(json.dumps({"ts_utc": "2026-12-10T00:00:00Z", "est_usd": 3.0}) + "\n" +
                         json.dumps({"ts_utc": "2026-12-22T00:00:00Z", "est_usd": 0.5}), encoding="utf-8")
            self.assertEqual(B.committed_all_usd("2026-12", a, b), 11.4)   # 10 (panel) + 0.9 (posterior) + 0.5 (B posterior)


class TestExtraRate(unittest.TestCase):
    def test_extra_rate_included_in_worst_case(self):
        j = dict(B.load_job("m0_smoke"))
        base = B.worst_case_usd(j)
        j2 = dict(j, extra_rate_usd_h=0.8)
        self.assertAlmostEqual(B.worst_case_usd(j2) - base, 0.8 * j["max_minutes"] / 60.0, places=1)
        self.assertTrue(any("extra_rate" in e for e in B.validate_job(dict(j, extra_rate_usd_h=-1))))


class TestPreludeProbe(unittest.TestCase):
    def test_selftest_and_job_spec(self):
        import subprocess
        r = subprocess.run([sys.executable, str(MT / "b5_prelude.py"), "--selftest"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        j = B.load_job("b5_prelude_probe")
        self.assertEqual((j["gpu"], j["engine"], j["trains"]), ("L4", "llamacpp", False))
        self.assertLessEqual(B.worst_case_usd(j), j["max_usd"])


class TestPreludeS1(unittest.TestCase):
    def test_selftests(self):
        import subprocess
        for s in ("b5_prelude.py", "b5_hf_ppl.py", "kld_blocks.py"):
            r = subprocess.run([sys.executable, str(MT / s), "--selftest"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, s + r.stdout + r.stderr)

    def test_jobs_valid_and_pinned(self):
        for n in ("b5_prelude_s1a", "b5_prelude_s1b"):
            j = B.load_job(n)
            self.assertEqual(B.validate_job(j), [], n)
            self.assertEqual((j["gpu"], j["variant"], j["engine"], j["trains"]), ("L4", "big", "llamacpp", False))
            self.assertGreater(j["extra_rate_usd_h"], 0)
        a, b = B.load_job("b5_prelude_s1a"), B.load_job("b5_prelude_s1b")
        self.assertRegex(a["sources"]["safetensors"]["sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(a["sources"]["revision"], r"^[0-9a-f]{40}$")
        keys = [m["key"] for m in b["sources"]["models"]]
        self.assertEqual(len(keys), len(set(keys)))
        for m in b["sources"]["models"]:
            if m["kind"] == "rc":
                self.assertRegex(m["sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(m["revision"], r"^[0-9a-f]{12,40}$")
            else:
                self.assertIn(m["type"], {"Q4_0", "Q4_K_M", "Q3_K_M", "Q2_K"})   # solo tipos que no exigen imatrix
        # el peor caso de ambos pasos junto tiene que caber en el saldo de diciembre
        self.assertLess(B.worst_case_usd(a) + B.worst_case_usd(b), B.experiments_limit_usd("2026-12") - 17.5)


class TestPreludeS2(unittest.TestCase):
    def test_s2_job_valid_and_gates_declared(self):
        j = B.load_job("b5_prelude_s2")
        self.assertEqual(B.validate_job(j), [])
        s = j["sources"]
        self.assertEqual(s["smoke_gates"]["ref_point"], "fq_" + "iq2_xxs")
        self.assertIn("IQ2_XXS", s["fq_low_types"])
        self.assertEqual(len(s["corpus_sha256"]), 3)
        self.assertLess(s["candidate_mib_range"][0], s["candidate_mib_range"][1])
        import re
        rx = re.compile(s["candidate"]["tensor_rules"][0]["pattern"])
        self.assertEqual([i for i in range(36) if rx.search(f"blk.{i}.ffn_down.weight")], list(range(8)) + list(range(28, 36)))


class TestPreludeS5(unittest.TestCase):
    def test_s5_job_valid_and_covers_s2_quants(self):
        j = B.load_job("b5_prelude_s5")
        self.assertEqual(B.validate_job(j), [])
        s2 = B.load_job("b5_prelude_s2")["sources"]
        have = {"cand"} | {"fq_" + t.lower() for t in s2["fq_low_types"]}
        self.assertEqual(set(j["sources"]["order"]), have)
        self.assertEqual(j["sources"]["vram_ctx"], [4096, 32768])


class TestPreludeOwn(unittest.TestCase):
    def test_own_job_valid(self):
        j = B.load_job("b5_prelude_own")
        self.assertEqual(B.validate_job(j), [])
        self.assertEqual([m["type"] for m in j["sources"]["models"]], ["Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K"])
        self.assertTrue(all(m["expected_kld"] > 0 and m["expected_mib"] > 3000 for m in j["sources"]["models"]))
