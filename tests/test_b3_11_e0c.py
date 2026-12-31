"""B3.11 · E0c: generador con profundidad, runner con --depths y lógica de decisión. Datos SINTÉTICOS.

Run: python3 -m unittest tests/test_b3_11_e0c.py -v
"""
import os
import sys
import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "b3_11_e0a_state_mechanism"))
sys.path.insert(0, HERE)
import e0a_tasks as T  # noqa: E402
import e0c_analyze as C  # noqa: E402


class CharTok:
    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [ord(c) % 1000 for c in s]}


class TestTasksDepth(unittest.TestCase):
    def test_depth_position_length_and_texts(self):
        tok = CharTok()
        nat = "lorem ipsum dolor sit amet " * 3000
        for f in ("R1", "R2", "R3", "N"):
            for d in (0.0, 0.25, 0.5, 1.0):
                ctx, q, a, key = T.build_depth(tok, f, 4096, 8, d, nat)
                self.assertEqual(len(ctx), 4096)
                nd = [ord(c) % 1000 for c in T.needle(key)]
                head = len(T.INTRO)
                pos = next(i for i in range(len(ctx)) if ctx[i:i + len(nd)] == nd)
                need = 4096 - head - len(nd)
                self.assertEqual(pos, head + int(round(d * need)))
        self.assertEqual(len(set(T.R_TEXTS.values())), 3)
        self.assertFalse(any(ch.isdigit() for t in T.R_TEXTS.values() for ch in t))
        self.assertEqual(T.R_TEXTS["R1"], T.REPEAT)

    def test_build_unchanged(self):   # E0a y E0a-32K usan build(); no debe cambiar
        tok = CharTok()
        ctx, _, _, key = T.build(tok, "R", 2048, 0)
        self.assertEqual(ctx[:len(T.INTRO)], [ord(c) % 1000 for c in T.INTRO])
        self.assertEqual(key, T.passkey_value(0))


def synth(ctrl=True, hot_texts=("R1", "R2", "R3"), harm=True, drop=None):
    rng = np.random.default_rng(0)
    heads, margins = [], []
    for m in C.MODELS:
        for f, d, s in C.prompts():
            if drop == (m, f, d, s):
                continue
            for layer in (24, 25, 26):
                for h in range(4):
                    base = 10.0 * (1 + 0.1 * h) * np.exp(rng.normal(0, 0.02))
                    v = base * (1.0 if f == "N" else 0.5)
                    if m == "gdp_v2" and f in hot_texts and layer == 25 and h < 2:
                        v = base * 8.0
                    heads.append({"model": m, "filler": f, "length": C.LENGTH, "seq": s, "depth": d, "layer": layer,
                                  "head": h, "norm_trace": [v, v], "max_A2": 0.99})
            mar = -1.0 + rng.normal(0, 0.05)
            if ctrl and m == "gdp_v1":
                mar -= 3.0
            if harm and m == "gdp_v2" and f in C.R_FILLERS:
                mar -= 2.0
            margins.append({"model": m, "filler": f, "length": C.LENGTH, "seq": s, "depth": d, "precision": "fp32",
                            "margin": mar, "first_token_hit": mar > -2})
    return heads, margins


class TestE0cAnalyze(unittest.TestCase):
    def test_all(self):
        out = C.analyze(*synth())
        self.assertEqual(out["verdict"], "OK")
        self.assertTrue(out["C_positive_control"]["visible"])
        self.assertTrue(out["H1g_generalization"]["supported"])
        self.assertTrue(out["H1g_location"]["localized"])
        self.assertTrue(out["H3_harm"]["supported"])
        self.assertTrue(any("confirmatoria" in a for a in out["E0b_arms"]))
        self.assertTrue(out["reading"].startswith("E0b completo"))

    def test_only_one_text_and_no_control(self):
        out = C.analyze(*synth(ctrl=False, hot_texts=("R1",), harm=False))
        self.assertFalse(out["C_positive_control"]["visible"])
        self.assertEqual(out["H1g_generalization"]["n_texts_supported"], 1)
        self.assertFalse(out["H1g_generalization"]["supported"])
        self.assertFalse(out["H3_harm"]["supported"])
        self.assertEqual(len(out["E0b_arms"]), 1)
        self.assertTrue(out["reading"].startswith("control no visible"))

    def test_general_footprint_without_control_is_exploratory(self):
        out = C.analyze(*synth(ctrl=False))
        self.assertTrue(any("exploratoria" in a for a in out["E0b_arms"]))

    def test_missing_cell(self):
        out = C.analyze(*synth(drop=("gdn", "R2", 0.5, 9)))
        self.assertEqual(out["verdict"], "INVALID_INPUT")


@unittest.skipIf(torch is None, "PyTorch no instalado")
class TestRunnerDepth(unittest.TestCase):
    def test_records_and_resume_keys_carry_depth(self):
        import json
        import tempfile
        from pathlib import Path
        import e0a_math as M
        import e0a_run as RUN
        from test_b3_11_e0a_math import _fake_kernels, _fake_model
        kernels = _fake_kernels(M)
        model, make_cache = _fake_model(kernels)
        handles = RUN.install_hooks(model, kernels)
        try:
            ctx = torch.randint(0, 50, (128,)).tolist()
            res = RUN.run_sequence(model, make_cache, ctx, [1], [2, 3], [128], 64, "cpu", bf16_replay=False,
                                   log=lambda *_: None)
        finally:
            RUN.uninstall_hooks(handles, kernels)
        recs = RUN.records("gdp_v2", "R2", 8, [128], 64, res, depth=0.25)
        self.assertTrue(all(r["depth"] == 0.25 for r in recs))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "h.jsonl"
            RUN.append_lines(p, recs[:1] + [dict(recs[0], depth=None, filler="R")])
            self.assertEqual(RUN.done_keys(p), {("gdp_v2", "R2", 8, 0.25), ("gdp_v2", "R", 8, None)})
            json.loads(p.read_text().splitlines()[0])


if __name__ == "__main__":
    unittest.main()
