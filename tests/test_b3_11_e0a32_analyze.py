"""B3.11 · E0a-32K: lógica de decisión con datos SINTÉTICOS (no son resultados).

Run: python3 -m unittest tests/test_b3_11_e0a32_analyze.py -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "b3_11_e0a_state_mechanism"))
import e0a32_analyze as A  # noqa: E402


def synth(v2_hot=True, ctrl=True, v2_growth=1.3, drop=None, zero_head=False, seed=0):
    """3 capas x 4 cabezas. Con v2_hot, en v2 la capa 1 (solo 2 cabezas) se dispara con R; el resto de cabezas igual."""
    rng = np.random.default_rng(seed)
    heads, margins = [], []
    for m in A.MODELS:
        for f in A.FILLERS:
            for L in A.LENGTHS:
                for s in A.SEEDS:
                    if drop == (m, f, L, s):
                        continue
                    for layer in range(3):
                        for h in range(4):
                            base = 10.0 * (1 + 0.1 * h) * np.exp(rng.normal(0, 0.02))
                            v = base * (1.0 if f == "N" else 0.5)          # R < N salvo las cabezas calientes
                            if v2_hot and m == "gdp_v2" and f == "R" and layer == 1 and h < 2:
                                g = {16384: 1.0, 24576: 1.0, 32768: v2_growth}[L]
                                v = base * 8.0 * g
                            if zero_head and m == "gdn" and f == "N" and layer == 0 and h == 0:
                                v = 0.0
                            heads.append({"model": m, "filler": f, "length": L, "seq": s, "layer": layer, "head": h,
                                          "norm_trace": [v * 0.9, v, v], "max_A2": 0.99})
                    mar = -1.0
                    if ctrl and m == "gdp_v1" and f == "R" and L == 32768:
                        mar = -3.0
                    margins.append({"model": m, "filler": f, "length": L, "seq": s, "precision": "fp32",
                                    "margin": mar + rng.normal(0, 0.01), "first_token_hit": mar > -2})
    return heads, margins


class TestE0a32(unittest.TestCase):
    def test_all_supported(self):
        out = A.analyze(*synth())
        self.assertEqual(out["verdict"], "OK")
        self.assertTrue(out["H1_32K"]["supported"])
        self.assertTrue(out["H1_24K_replication"]["supported"])
        self.assertTrue(out["H1b_concentration"]["supported"])    # la cabeza mediana no se mueve
        self.assertTrue(out["H2_growth_24K_32K"]["supported"])
        self.assertTrue(out["C_positive_control"]["visible"])
        self.assertTrue(any("norm_cap" in a for a in out["E0b_arms"]))
        self.assertEqual(out["E2_argmax_layer_32K"]["gdp_v2/R"], {1: 5})

    def test_null(self):
        out = A.analyze(*synth(v2_hot=False, ctrl=False))
        self.assertFalse(out["H1_32K"]["supported"])
        self.assertFalse(out["H2_growth_24K_32K"]["supported"])
        self.assertFalse(out["C_positive_control"]["visible"])
        self.assertEqual(len(out["E0b_arms"]), 1)

    def test_h1_without_control_is_flagged(self):
        out = A.analyze(*synth(ctrl=False, v2_growth=1.0))
        self.assertTrue(out["H1_32K"]["supported"])
        self.assertFalse(out["H2_growth_24K_32K"]["supported"])
        self.assertTrue(any(a.startswith("NOTE") for a in out["E0b_arms"]))

    def test_missing_cell_and_margin(self):
        out = A.analyze(*synth(drop=("gdp_v1", "N", 24576, 5)))
        self.assertEqual(out["verdict"], "INVALID_INPUT")
        heads, margins = synth()
        out = A.analyze(heads, [x for x in margins if not (x["model"] == "gdn" and x["length"] == 16384)])
        self.assertEqual(out["verdict"], "INVALID_INPUT")

    def test_layer_norm_is_exact(self):
        cell = {"layers": {0: [np.array([3.0, 3.0]), np.array([4.0, 4.0])], 1: [np.array([1.0, 1.0])]}}
        self.assertEqual(A.layer_max(cell), (5.0, 0))

    def test_zero_head_does_not_crash(self):
        out = A.analyze(*synth(zero_head=True))
        self.assertEqual(out["verdict"], "OK")


if __name__ == "__main__":
    unittest.main()
