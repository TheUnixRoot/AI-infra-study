"""B3.11 · Guarda de cabezas con norma 0 (desviación posterior a los datos). Datos SINTÉTICOS.

Run: python3 -m unittest tests/test_b3_11_e0a_guarded.py -v
"""
import os
import sys
import unittest

LAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "b3_11_e0a_state_mechanism")
sys.path.insert(0, LAB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e0a_analyze as E  # noqa: E402
import e0a_analyze_guarded as G  # noqa: E402
from test_b3_11_e0a_analyze import synth  # noqa: E402


def kill(recs, model, layer, head, filler="N", length=None):
    for r in recs:
        if (r["model"], r["layer"], r["head"], r["filler"]) == (model, layer, head, filler) and \
                (length is None or r["length"] == length):
            r["norm_trace"] = [0.0 for _ in r["norm_trace"]]
    return recs


class TestGuarded(unittest.TestCase):
    def test_frozen_analyzer_fails_and_guard_recovers(self):
        recs = kill(synth("M2"), "gdp_v1", 0, 3)
        recs = kill(recs, "gdn", 2, 5, filler="R", length=E.L_MID)
        with self.assertRaises(ZeroDivisionError):
            E.analyze(recs)
        out = G.run(recs)
        self.assertEqual(out["verdict"], "OK")
        self.assertEqual({(x["model"], x["layer"], x["head"]) for x in out["guard"]["excluded"]},
                         {("gdp_v1", 0, 3), ("gdn", 2, 5)})
        self.assertEqual(out["models"]["gdp_v1"]["n_heads"], 47)
        self.assertEqual(out["models"]["gdp_v2"]["n_heads"], 48)
        self.assertTrue(out["guard"]["robust"])          # 1 cabeza de 48 no mueve medianas tan lejos del umbral
        self.assertTrue(out["models"]["gdp_v2"]["M2_supported"])

    def test_no_dead_heads_equals_frozen(self):
        recs = synth("M3")
        a, b = E.analyze(recs), G.run(recs)
        self.assertEqual(b["guard"]["excluded"], [])
        for k in ("M1", "E0b_arms", "anomaly_reproduced_le_24K", "v2_summary"):
            self.assertEqual(a[k], b[k])

    def test_flip_is_reported(self):
        recs = synth("M2")
        for layer in range(6):           # la mitad de las cabezas de gdn muertas en N: la mediana puede cruzar
            for head in range(4):
                kill(recs, "gdn", layer, head)
        out = G.run(recs)
        self.assertEqual(out["guard"]["sensitivity"]["gdn"]["n_dead"], 24)
        self.assertFalse(out["guard"]["robust"])


if __name__ == "__main__":
    unittest.main()
