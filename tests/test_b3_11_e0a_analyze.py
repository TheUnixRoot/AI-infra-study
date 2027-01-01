"""B3.11 · Tests of the E0a decision logic with SYNTHETIC data (not results: they only exercise every branch).

Run: python3 -m unittest tests/test_b3_11_e0a_analyze.py -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "b3_11_e0a_state_mechanism"))
import e0a_analyze as E  # noqa: E402


def synth(mechanism="M2", expansive_frac=0.0, drop_cell=None, seed=1):
    rng = np.random.default_rng(seed)
    recs = []
    for m in E.MODELS:
        for layer in range(6):
            for head in range(8):
                cos = rng.uniform(0.7, 0.98)
                alpha = rng.uniform(0.90, 0.999)
                vnorm = rng.uniform(0.8, 1.2)
                base = rng.uniform(50, 100)
                if m == "gdn":
                    ratio, growth = 1.0, 1.0
                elif mechanism == "M2":
                    ratio, growth = (1 / np.sqrt(1 - cos ** 2)) * np.exp(rng.normal(0, 0.05)), 1.0
                else:  # M3
                    ratio, growth = (1 / (1 - alpha)) ** 0.3 * np.exp(rng.normal(0, 0.05)), 1.5
                for f in ("R", "N"):
                    for L in E.LENGTHS:
                        if drop_cell == (m, f, L):
                            continue
                        r24 = base * ratio if f == "R" else base
                        if L == E.L_MAX:
                            mx = r24
                        elif L == E.L_MID:
                            mx = r24 / growth if f == "R" else base
                        else:
                            mx = r24 / growth ** 2 if f == "R" else base
                        for seq in range(2):
                            recs.append({
                                "model": m, "filler": f, "length": L, "seq": seq, "layer": layer, "head": head,
                                "norm_trace": [mx * 0.5, mx],
                                "max_A2": 1.05 if rng.random() < expansive_frac else 0.99,
                                "cos12_median": None if m == "gdn" else cos,
                                "alpha_mean": alpha, "v_norm_mean": vnorm,
                                "frac_beta_gt_1_9": 0.0,
                                "delta_bf16": (0.004 * (ratio if f == "R" else 1.0)) if L == E.L_MAX else None,
                            })
    return recs


class TestE0a(unittest.TestCase):
    def test_m2_scenario(self):
        out = E.analyze(synth("M2"))
        self.assertEqual(out["verdict"], "OK")
        v2 = out["models"]["gdp_v2"]
        self.assertTrue(v2["M2_supported"])
        self.assertFalse(v2["M3_supported"])
        self.assertTrue(v2["S"]["supported"])
        self.assertTrue(out["anomaly_reproduced_le_24K"])
        self.assertFalse(out["M1"]["supported"])
        self.assertTrue(any("norm_cap" in a for a in out["E0b_arms"]))
        self.assertTrue(any("bf16_state" in a for a in out["E0b_arms"]))

    def test_m3_scenario(self):
        out = E.analyze(synth("M3"))
        v2 = out["models"]["gdp_v2"]
        self.assertTrue(v2["M3_supported"])
        self.assertFalse(v2["M2_supported"])

    def test_m1_flag(self):
        out = E.analyze(synth("M2", expansive_frac=0.2))
        self.assertTrue(out["M1"]["supported"])
        self.assertTrue(any(a.startswith("M1") for a in out["E0b_arms"]))

    def test_missing_cell_is_invalid(self):
        out = E.analyze(synth("M2", drop_cell=("gdp_v1", "N", 16384)))
        self.assertEqual(out["verdict"], "INVALID_INPUT")

    def test_late_norm_ignores_extreme_value_bias(self):
        # Stationary noise: the max of 48 points beats the max of 32, the late median does not move.
        rng = np.random.default_rng(0)
        long = list(100 + rng.normal(0, 5, 48))
        short = long[:32]
        self.assertGreaterEqual(max(long), max(short))
        self.assertLess(abs(E.late_norm(long) / E.late_norm(short) - 1), 0.1)

    def test_spearman_ties(self):
        self.assertAlmostEqual(E.spearman([1, 2, 2, 3], [1, 2, 2, 3]), 1.0)


if __name__ == "__main__":
    unittest.main()
