"""Tests offline (CPU pura, sin red) de b3_5_qwen4_ladder: unidades PLE, C5, estadística pareada, gates, splits, licencias."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
B35 = REPO / "b3_5_qwen4_ladder"
if str(B35) not in sys.path:
    sys.path.insert(0, str(B35))

from ladder import gates, ladder, manifest, paired_stats, ple_layout, select_c5, splits, text_metrics  # noqa: E402


def _load_extract_ple_v2():
    """Importa el script de b3_4 restaurando el entorno (al importarse reescribe HF_HOME/TMP)."""
    saved = dict(os.environ)
    try:
        path = REPO / "b3_4_qwen4_9b_surgery" / "scripts" / "extract_ple_v2.py"
        spec = importlib.util.spec_from_file_location("extract_ple_v2_ref", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        os.environ.clear()
        os.environ.update(saved)


class TestPleUnits(unittest.TestCase):
    def test_matches_b3_4_reference(self):
        ref = _load_extract_ple_v2()
        for b in (74_000, 250_000, 1_500_000):
            self.assertEqual(ple_layout.head_layout(b), ref.head_layout(b))

    def test_base_is_per_head(self):
        r = ple_layout.table_size(74_000)
        self.assertEqual((r["rows_raw"], r["rows_padded"]), (1_185_514, 1_185_792))   # contrato de b3_4
        for b in ple_layout.SWEEP_BASES:
            rows = ple_layout.table_size(b)["rows_raw"]
            self.assertTrue(16 * b <= rows < 16 * b + 16 * 2000, (b, rows))

    def test_sweep_sizes(self):
        gb = [r["bf16_gb"] for r in ple_layout.sweep_table()]
        self.assertAlmostEqual(gb[0], 0.304, places=2)
        self.assertAlmostEqual(gb[-1], 6.144, places=2)
        self.assertEqual(gb, sorted(gb))


class TestSelectC5(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.reap = rng.gamma(0.5, 1.0, size=(8, 256))
        self.reap_bb = rng.gamma(0.5, 1.0, size=256)
        self.hits_bb = rng.integers(0, 1000, size=256).astype(float)

    def test_size_and_protection(self):
        keep = select_c5.select_c5(self.reap, self.reap_bb, self.hits_bb, k=128)
        self.assertEqual(len(keep), 128)
        self.assertEqual(len(set(keep.tolist())), 128)
        prot = np.argsort(-self.hits_bb, kind="stable")[:8]
        self.assertTrue(set(prot.tolist()) <= set(keep.tolist()))

    def test_protection_is_unconditional(self):
        hits = np.zeros(256)
        hits[:8] = 1000
        reap_bb = np.ones(256)
        reap_bb[:8] = 0                      # backbone REAP nulo en los protegidos: deben entrar igual
        reap = np.ones((8, 256))
        reap[:, :8] = 0
        keep = select_c5.select_c5(reap, reap_bb, hits, k=32)
        self.assertTrue(set(range(8)) <= set(keep.tolist()))

    def test_domain_scale_invariance(self):
        a = select_c5.select_c5(self.reap, self.reap_bb, self.hits_bb, k=96)
        big = self.reap.copy()
        big[3] *= 1000.0                     # un dominio con normas 1000x no debe monopolizar
        b = select_c5.select_c5(big, self.reap_bb, self.hits_bb, k=96)
        np.testing.assert_array_equal(a, b)

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            select_c5.select_c5(self.reap, self.reap_bb, self.hits_bb, k=4)

    def test_all_layers_uniform_k(self):
        L = 3
        keeps = select_c5.select_c5_all_layers(np.stack([self.reap] * L), np.stack([self.reap_bb] * L),
                                               np.stack([self.hits_bb] * L), k=48)
        self.assertEqual([len(k) for k in keeps], [48] * L)


class TestPairedStats(unittest.TestCase):
    def test_mcnemar(self):
        a = np.array([1] * 5 + [0] * 5)
        b = np.array([0] * 5 + [0] * 5)
        r = paired_stats.mcnemar_exact(a, b)
        self.assertEqual((r["n10"], r["n01"]), (5, 0))
        self.assertAlmostEqual(r["p"], 0.0625)
        self.assertEqual(paired_stats.mcnemar_exact(a, a)["p"], 1.0)

    def test_bootstrap_identical_and_better(self):
        rng = np.random.default_rng(1)
        a = {"x": rng.integers(0, 2, 200), "y": rng.integers(0, 2, 150)}
        same = paired_stats.paired_bootstrap_macro(a, a, resamples=500)
        self.assertEqual((same["delta"], same["ci_low"], same["ci_high"]), (0.0, 0.0, 0.0))
        better = {k: np.ones_like(v) for k, v in a.items()}
        r = paired_stats.paired_bootstrap_macro(better, a, resamples=500)
        self.assertGreater(r["ci_low"], 0)

    def test_unpaired_rejected(self):
        with self.assertRaises(ValueError):
            paired_stats.paired_bootstrap_macro({"x": np.ones(3)}, {"x": np.ones(4)})

    def test_gpqa_se(self):
        self.assertTrue(2.5 <= paired_stats.binomial_se_pct(0.3, 198) <= 3.6)


class TestGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = gates.load(B35 / "gates.json")

    def test_preregistered_and_valid(self):
        self.assertEqual(gates.validate(self.doc), [])
        self.assertEqual(self.doc["status"], "preregistered")
        for gid in ("G0", "G-PLE", "G-K", "G-1c-trigger", "G-1c-accept", "G-S0-vllm", "G-S0-sglang", "G-S0-exps",
                    "G-S0-gate", "G-2", "G-B2.2", "G-3A", "G-3B-go", "G-3B-k32"):
            self.assertIn(gid, self.doc["gates"])

    def test_gpqa_never_sole_trigger(self):
        trig = self.doc["gates"]["G-1c-trigger"]["checks"]
        self.assertFalse(any("gpqa" in c["lhs"] for c in trig))
        self.assertTrue(any(c["lhs"].startswith("kl.") for c in trig))
        self.assertTrue(any(c["lhs"].startswith("macro_qa.ci95_low") for c in trig))

    def test_g0(self):
        self.assertEqual(gates.evaluate(self.doc, "G0", {"ppl_base8.0": 6.92})["decision"], "continue")
        self.assertFalse(gates.evaluate(self.doc, "G0", {"ppl_base8.0": 9686.0})["passed"])
        self.assertEqual(gates.evaluate(self.doc, "G0", {})["status"], "incomplete")

    def test_requires_blocks(self):
        v = gates.evaluate(self.doc, "G-K", {"kl.1b_k128": 0.1, "kl.1b_k144": 0.1}, prior={})
        self.assertEqual(v["status"], "blocked")

    def test_trigger_and_refs(self):
        m = {"kl.1a": 0.10, "kl.1b": 0.15, "macro_qa.ci95_low.1b-0": -1.0}
        self.assertTrue(gates.evaluate(self.doc, "G-1c-trigger", m, {"G-K": {"passed": True}})["decision"].startswith("skip_1c"))
        m["kl.1b"] = 0.25
        self.assertTrue(gates.evaluate(self.doc, "G-1c-trigger", m, {"G-K": {"passed": True}})["decision"].startswith("run_1c"))

    def test_ab_choice_gate_decided_unlocks_and_resolves_winner_keys(self):
        m = {
            "kl.1a.ple_b1500000_t1": 0.15724,
            "kl.1b_k128": 0.3401,
            "kl.1b_k144": 0.27399,
            "macro_mc.ci95_high.1b_k128-1b_k144": 2.333,
            "macro_qa.ci95_low.1b-0": -0.5,
        }
        prior = {
            "G-PLE": {"status": "decided", "passed": True, "winner": {"base": 1500000, "tau": 1}},
            "G-K": {"status": "decided", "passed": False, "decision": "K=144"},
        }
        v = gates.evaluate(self.doc, "G-1c-trigger", m, prior)
        self.assertEqual(v["status"], "decided")
        self.assertTrue(v["passed"])
        self.assertTrue(v["decision"].startswith("skip_1c"))
        # También resuelve claves etiquetadas con 1b_k144 y bloquea cuando el upstream es go/no-go real
        m2 = dict(m)
        del m2["macro_qa.ci95_low.1b-0"]
        m2["macro_qa.ci95_low.1b_k144-0"] = -2.5
        v2 = gates.evaluate(self.doc, "G-1c-trigger", m2, prior)
        self.assertTrue(v2["decision"].startswith("run_1c"))
        self.assertEqual(gates.evaluate(self.doc, "G-B2.2", {}, {"G-S0-sglang": {"status": "decided", "passed": False}})["status"], "blocked")
        self.assertEqual(gates.evaluate(self.doc, "G-3B-k32", {}, {"G-3B-go": {"status": "decided", "passed": False}})["status"], "blocked")

    def test_for_each_3b(self):
        m = {}
        for d in ("codificacion", "ciencia"):
            m[f"macro_qa_d.ci95_low.3B48-control.{d}"] = 1.0
            m[f"retention_macro_qa_d.3B48/2.{d}"] = 0.93
        self.assertTrue(gates.evaluate(self.doc, "G-3B-go", m)["passed"])
        m["retention_macro_qa_d.3B48/2.ciencia"] = 0.80
        self.assertFalse(gates.evaluate(self.doc, "G-3B-go", m)["passed"])

    def test_b22_requires_both_regimes(self):
        prior = {"G-S0-sglang": {"passed": True}}
        v = gates.evaluate(self.doc, "G-B2.2", {"ttft_p50_gain_pct.sglang_vs_vllm.real_regime": 30.0}, prior)
        self.assertEqual(v["status"], "incomplete")

    def test_select_ple(self):
        g = self.doc["gates"]["G-PLE"]
        m = {}
        for b in g["params"]["bases"]:
            for t in g["params"]["taus"]:
                m[f"kl.1a.ple_b{b}_t{t}"] = {74000: 0.30, 250000: 0.21, 500000: 0.205, 1000000: 0.20, 1500000: 0.20}[b] + 0.001 * t
        v = gates.evaluate(self.doc, "G-PLE", m, {"G0": {"passed": True}})
        self.assertEqual((v["winner"]["base"], v["winner"]["tau"]), (250000, 1))


class TestSplits(unittest.TestCase):
    def _recs(self):
        r = []
        for i in range(60):
            r.append({"id": f"q{i}", "domain": "legal" if i % 2 else "ciencia", "lang": "es", "kind": "qa", "family": f"f{i // 3}",
                      "messages": [{"role": "user", "content": f"pregunta número {i} sobre el tema {i // 3}"},
                                   {"role": "assistant", "content": f"respuesta {i}"}]})
        r.append({"id": "doc1", "domain": "ciencia", "lang": "en", "kind": "doc", "text": "a plain scientific document " * 5})
        r.append({"id": "nomsg", "domain": "ciencia", "lang": "en", "kind": "qa", "text": "qa sin messages"})
        r.append(dict(r[0], id="dup"))
        return r

    def test_disjoint_and_routing(self):
        res = splits.split(self._recs(), holdout_frac=0.3, force_holdout={"f0"}, window=6)
        pairs = [x for v in res["train_pairs"].values() for x in v]
        splits.assert_disjoint(res["holdout"], res["train_docs"], pairs)
        self.assertIn("f0", {x.get("family") for x in res["holdout"]})
        self.assertEqual([x["id"] for x in res["train_docs"]], ["doc1"])
        self.assertFalse(any(x["kind"] == "doc" for x in pairs))
        self.assertIn(("nomsg", "pair_kind_without_messages"), res["dropped"])
        self.assertEqual(res["report"]["duplicates"], 1)
        hold_fams = {x.get("family") for x in res["holdout"]}
        self.assertFalse(any(x.get("family") in hold_fams for x in pairs))

    def test_deterministic(self):
        a = splits.split(self._recs(), holdout_frac=0.3)["report"]
        b = splits.split(self._recs(), holdout_frac=0.3)["report"]
        self.assertEqual(a, b)

    def test_es_mix_caps_epochs(self):
        r = splits.es_mix(own_es_examples=100, public_es_examples=0, en_examples=3000)
        self.assertEqual(r["own_es_epochs"], 3)
        self.assertTrue(r["asymmetric"])
        r2 = splits.es_mix(own_es_examples=300, public_es_examples=5000, en_examples=2000)
        self.assertEqual((r2["own_es_epochs"], r2["es_share"]), (1, 0.5))
        with self.assertRaises(ValueError):
            splits.es_mix(10, 0, 10, max_epochs_own=4)


class TestManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = manifest.load(B35 / "datasets_manifest.json")

    def test_policy_ok(self):
        self.assertEqual(manifest.check(self.doc), [])

    def test_no_copyleft_or_nc_in_training(self):
        for d in self.doc["datasets"]:
            if set(d["use"]) & manifest.TRAIN_SETS:
                self.assertIn(d["license"], manifest.PERMISSIVE, d["id"])
        by_id = {d["id"]: d for d in self.doc["datasets"]}
        self.assertEqual(by_id["wikimedia/wikipedia"]["use"], ["eval"])
        self.assertEqual(by_id["SINAI/ALIA-es-legal-administrative"]["use"], ["excluded"])

    def test_violation_detected(self):
        bad = {"datasets": [{"id": "x", "license": "cc-by-sa-4.0", "use": ["healing_train"]}]}
        self.assertTrue(manifest.check(bad))

    def test_strict_requires_pinning(self):
        import copy
        doc = copy.deepcopy(self.doc)
        tr = next(d for d in doc["datasets"] if "healing_train" in d["use"])
        tr["revision"], tr["license_verified"] = None, False
        errs = manifest.check(doc, strict=True)
        self.assertTrue(any("revisión" in e for e in errs))
        self.assertTrue(any("licencia sin verificar" in e for e in errs))


class TestEscrituraAndLadder(unittest.TestCase):
    def test_prompts(self):
        rows = [json.loads(x) for x in (B35 / "eval" / "escritura_prompts.jsonl").read_text(encoding="utf-8").splitlines() if x]
        self.assertEqual(len(rows), 48)
        self.assertEqual(sum(r["lang"] == "es" for r in rows), 24)
        self.assertEqual(len({r["id"] for r in rows}), 48)

    def test_text_metrics(self):
        self.assertEqual(text_metrics.distinct_n(["a b c d"], 1), 1.0)
        self.assertGreater(text_metrics.repetition_rate("la la la la la la la la", 2), 0.5)
        self.assertEqual(text_metrics.repetition_rate("uno dos tres cuatro cinco", 2), 0.0)

    def test_ladder_validation(self):
        ok = {"schema": 1, "rungs": {"1b": {"lanes": {"analytic": {"precision": "bf16"},
                                                     "generative": {"precision": "fp8", "engine": "vllm@sha"}}}}}
        self.assertEqual(ladder.validate(ok), [])
        bad = {"schema": 1, "rungs": {"2": {"lanes": {"generative": {"precision": "q4_k_m", "engine": "x", "metrics": {"a": 1}}}}}}
        errs = ladder.validate(bad)
        self.assertTrue(any("precisión" in e for e in errs) and any("artefacto" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
