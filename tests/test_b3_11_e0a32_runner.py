"""B3.11 · E0a-32K: cambios del runner (cifras significativas, margen por longitud) con el modelo SINTÉTICO.

Run: python3 -m unittest tests/test_b3_11_e0a32_runner.py -v
"""
import os
import sys
import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "b3_11_e0a_state_mechanism"))
sys.path.insert(0, HERE)


@unittest.skipIf(torch is None, "PyTorch no instalado")
class TestRunner32(unittest.TestCase):
    def setUp(self):
        import e0a_math as M
        import e0a_run as RUN
        from test_b3_11_e0a_math import _fake_kernels, _fake_model
        self.RUN = RUN
        self.kernels = _fake_kernels(M)
        self.model, self.make_cache = _fake_model(self.kernels)

    def test_sig_keeps_tiny_norms(self):
        self.assertEqual(self.RUN.sig(3.2e-7), 3.2e-7)
        self.assertEqual(self.RUN.sig(1234.56789), 1234.568)
        self.assertNotEqual(self.RUN.sig(4e-6), 0.0)          # round(x, 5) lo dejaba en 0

    def test_intermediate_margin_matches_fresh_prefix_and_feeds_analyzer(self):
        import e0a32_analyze as A
        ctx = torch.randint(0, 50, (192,), generator=torch.Generator().manual_seed(0)).tolist()
        handles = self.RUN.install_hooks(self.model, self.kernels)
        try:
            res = self.RUN.run_sequence(self.model, self.make_cache, ctx, [1, 2], [3, 4], [64, 128, 192], 64, "cpu",
                                        bf16_replay=False, log=lambda *_: None, margin_lengths=(64, 128, 192))
            pre = self.RUN.run_sequence(self.model, self.make_cache, ctx[:128], [1, 2], [3, 4], [128], 64, "cpu",
                                        bf16_replay=False, log=lambda *_: None)
        finally:
            self.RUN.uninstall_hooks(handles, self.kernels)
        self.assertEqual(sorted(res["margins"]), [64, 128, 192])
        self.assertAlmostEqual(res["margins"][128][0], pre["margin"], places=4)   # la copia no contamina
        self.assertIsNone(res["delta"])
        recs = self.RUN.records("gdp_v2", "R", 3, [64, 128, 192], 64, res)
        self.assertTrue(all(isinstance(x, float) for r in recs for x in r["norm_trace"]))
        cell = A.cells(recs)[("gdp_v2", "R", 192, 3)]
        self.assertGreater(A.layer_max(cell)[0], 0)


if __name__ == "__main__":
    unittest.main()
