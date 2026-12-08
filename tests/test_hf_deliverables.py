"""Generador de entregables de HF (tools/hf_deliverables.py) con datos SINTETICOS: comprueba el montaje, las cifras de la card y los avisos, no ninguna calidad real."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import hf_deliverables as H  # noqa: E402


def tmp_root() -> Path:
    p = ROOT / "b3_2_gemma4_edge" / ".tmp"
    return p if p.exists() else Path(tempfile.gettempdir())


class TestHfDeliverables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(dir=str(tmp_root())))
        cls.gguf, cls.pack = cls.tmp / "m.gguf", cls.tmp / "p.safetensors"
        cls.gguf.write_bytes(b"GGUF" + b"x" * 4096)
        cls.pack.write_bytes(b"y" * 2048)
        cls.res = cls.tmp / "res"
        cls.res.mkdir()
        (cls.res / "final.json").write_text(json.dumps({"rule": "completed", "reason": "400 steps done", "step": 400, "seconds": 9000.0}))
        (cls.res / "plan.json").write_text(json.dumps({"optimizer": "adamw8bit"}))
        (cls.res / "train_log.jsonl").write_text(json.dumps({"step": 1, "loss": 2.0}) + "\n")
        (cls.res / "evals.jsonl").write_text(json.dumps({"step": 0, "kind": "full", "kl": 1.6}) + "\n")
        (cls.res / "gate_minute2.json").write_text(json.dumps({"status": "pass"}))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def args(self, model, ev, out, **kw):
        ns = type("A", (), {})()
        ns.model, ns.gguf, ns.pack, ns.results, ns.eval, ns.cand, ns.smoke, ns.bench, ns.out = model, self.gguf, self.pack, self.res, ev, kw.get("cand"), None, None, out
        return ns

    def gemma_eval(self, kld, same_top=70.0, ppl=50.0):
        p = self.tmp / "ev_g.json"
        p.write_text(json.dumps({"base": "f16.gguf", "chunks": 32, "ctx": 512, "ppl_base_f16": 38.28,
                                 "candidates": {"klqat": {"ppl": ppl, "kld_mean": kld, "kld_median": 0.3, "same_top_pct": same_top, "file_mib": 2600.0}}}))
        return p

    def test_gemma_card_uses_the_numbers_of_the_json_and_the_archived_baselines(self):
        out = self.tmp / "stage_g"
        self.assertEqual(H.build(self.args("gemma4", self.gemma_eval(0.62), out)), 0)
        st = out / "Gemma-4-E2B-KLQAT-PQ2_0"
        card = (st / "README.md").read_text(encoding="utf-8")
        self.assertTrue(card.startswith("---\nlicense: apache-2.0\nbase_model: google/gemma-4-E2B-it-qat-q4_0-unquantized"))
        for needle in ("0.620", "50.00", "70.0 %", "1.106", "0.059", "71.09", "40.84", "gemma-4-E2B-it-KLQAT-PQ2_0.gguf", "AdamW 8-bit", "not a production model", "Single seed"):
            self.assertIn(needle, card, needle)
        self.assertIn("does **not** reach Google official `Q4_0`", card)          # KLD 0.62 > 0.059: la card NO lo presenta como mejor
        self.assertIn("0.62", card)
        self.assertEqual(H.check(type("C", (), {"model": "gemma4", "stage": st})()), 0)
        self.assertTrue((st / "metrics" / "train_log.jsonl").exists())
        self.assertEqual((st / "m.gguf").exists() or (st / "gemma-4-E2B-it-KLQAT-PQ2_0.gguf").exists(), True)

    def test_a_better_than_reference_result_is_stated_only_if_the_numbers_support_it(self):
        out = self.tmp / "stage_g2"
        H.build(self.args("gemma4", self.gemma_eval(0.03, same_top=92.0), out))
        card = (out / "Gemma-4-E2B-KLQAT-PQ2_0" / "README.md").read_text(encoding="utf-8")
        self.assertIn("matches or beats Google official `Q4_0`", card)
        out2 = self.tmp / "stage_g3"
        H.build(self.args("gemma4", self.gemma_eval(1.5, same_top=40.0), out2))
        card2 = (out2 / "Gemma-4-E2B-KLQAT-PQ2_0" / "README.md").read_text(encoding="utf-8")
        self.assertIn("It does not improve on the untrained recipe", card2)        # peor que el PTQ (1.106): se dice

    def test_qwen_card_reads_the_archived_4b_baselines_and_the_eval_pq2_format(self):
        ev = self.tmp / "ev_q.json"
        ev.write_text(json.dumps({"tag": "t", "gguf": "x.gguf", "file_mib": 1100.0,
                                  "ppl": {"ppl": 20.0, "ppl_base": 8.15, "kld_mean": 0.8, "same_top_pct": 60.0, "ppl_peak_vram_mib": 1347.0},
                                  "bench": {"pp512_tok_s": 250.0, "tg128_tok_s": 27.0, "peak_vram_mib": 1737.0},
                                  "duel": {f"p{i}": "text" for i in range(10)}}))
        out = self.tmp / "stage_q"
        self.assertEqual(H.build(self.args("qwen4b", ev, out)), 0)
        card = (out / "Qwen3.5-4B-KLQAT-PQ2_0" / "README.md").read_text(encoding="utf-8")
        for needle in ("32.73", "1.436", "14.45", "0.506", "0.800", "27.0 tokens/s", "10-prompt greedy smoke test", "Q8_0"):
            self.assertIn(needle, card, needle)
        self.assertIn("base_model: Qwen/Qwen3.5-4B", card)

    def test_check_detects_an_incomplete_stage(self):
        out = self.tmp / "stage_g4"
        H.build(self.args("gemma4", self.gemma_eval(0.62), out))
        st = out / "Gemma-4-E2B-KLQAT-PQ2_0"
        (st / "gemma-4-E2B-it-KLQAT-pack.safetensors").unlink()
        self.assertEqual(H.check(type("C", (), {"model": "gemma4", "stage": st})()), 1)

    def test_large_files_are_linked_not_copied(self):
        out = self.tmp / "stage_g5"
        H.build(self.args("gemma4", self.gemma_eval(0.62), out))
        import os
        self.assertTrue(os.path.samefile(self.gguf, out / "Gemma-4-E2B-KLQAT-PQ2_0" / "gemma-4-E2B-it-KLQAT-PQ2_0.gguf"))


if __name__ == "__main__":
    unittest.main()
