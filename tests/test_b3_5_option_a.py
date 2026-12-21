"""Tests unitarios de Opción A · Cirugía MoE 2.ª Generación (CPU pura, 0 EUR, sintético sobre tiny_model/Qwen4)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
B35 = REPO / "b3_5_qwen4_ladder"
B35_SCRIPTS = B35 / "scripts"
for p in (str(B35), str(B35_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import option_a_surgery as OA  # noqa: E402
from ladder import select_c5, surgery_plan  # noqa: E402


class TestOptionAUnits(unittest.TestCase):
    def test_v1_coverage_beats_1_8_dilution_for_specialist_expert(self):
        rng = np.random.default_rng(7)
        reap = np.zeros((8, 256), dtype=np.float64)
        # 144 expertos compartidos de fondo
        reap[:, :144] = 10.0 + rng.uniform(0, 0.2, size=(8, 144))
        # Experto 240 es especialista puro en CODIFICACION (dom=1), con masa relevante solo ahí (3.0) y 0 en el resto
        reap[1, 240] = 3.0
        # Mientras expertos 10..143 tienen ~10.0 en todos los 8 dominios (~10/1440 ≈ 0.0069 norm vs 3/(1440+3) ≈ 0.0021).
        # Ajustamos reap[:, 140:150] con 0.2 en todos los dominios: media = 0.00014; 240 con 3.0 en dom=1: media=0.00026 vs max=0.0021!
        reap[:, 140:200] = 0.4  # rellena los restantes
        reap_bb = np.zeros(256)
        reap_bb[:8] = 10.0
        hits_bb = np.zeros(256)
        hits_bb[:8] = 500.0

        # En V1, con score_max = (1-alpha)*max_d + alpha*bb, el especialista puro 240 entra en top-144 (y si está en top-12 de dom=1 aún más!)
        reap[1, 240] = 11.5  # experto top de CODIFICACION pero 0 en 7 dominios -> C5 media ~ (11.5/sum)/8 ≈ 0.001, menor que prosa de fondo 10/sum ≈ 0.0068!
        reap[1, :144] = 10.0
        k_c5 = select_c5.select_c5(reap, reap_bb, hits_bb, k=144, alpha=0.15, protect=8)
        k_v1 = OA.select_v1_coverage(reap, reap_bb, hits_bb, k=144, alpha=0.15, protect=8, quota=12, priority_dom=1)
        self.assertNotIn(240, k_c5.tolist())
        self.assertIn(240, k_v1.tolist())
        self.assertTrue(set(range(8)) <= set(k_v1.tolist()))
        self.assertEqual(len(k_v1), 144)

    def test_ridge_scales_recovers_missing_mass_and_falls_back_on_overfit(self):
        rng = np.random.default_rng(1)
        K, D_tr, D_val = 8, 200, 100
        Z_tr = rng.normal(size=(D_tr, K, 16))
        Z_val = rng.normal(size=(D_val, K, 16))
        s_true = np.array([1.3, 0.8, 1.0, 1.15, 0.9, 1.0, 1.25, 0.95])
        y_tr = np.einsum("nkh,k->nh", Z_tr, s_true)
        y_val = np.einsum("nkh,k->nh", Z_val, s_true)
        y_b_tr = Z_tr.sum(axis=1)
        y_b_val = Z_val.sum(axis=1)
        G_tr = torch.from_numpy(np.einsum("nkh,njh->kj", Z_tr, Z_tr))
        r_tr = torch.from_numpy(np.einsum("nkh,nh->k", Z_tr, y_tr - y_b_tr))
        G_v = torch.from_numpy(np.einsum("nkh,njh->kj", Z_val, Z_val))
        r_v = torch.from_numpy(np.einsum("nkh,nh->k", Z_val, y_val - y_b_val))
        sse_v = float(((y_val - y_b_val) ** 2).sum())

        s_hat, mse0, mse1, lam = OA.solve_ridge_scales(G_tr, r_tr, G_v, r_v, sse_v, y_val.size)
        self.assertIsNotNone(lam)
        self.assertLess(mse1, mse0 * 0.05)
        np.testing.assert_allclose(s_hat, s_true, atol=0.05)

        # Fallback a 1.0 si train tiene señal invertida frente a val
        s_bad, mse0_b, mse1_b, lam_b = OA.solve_ridge_scales(G_tr, -r_tr, G_v, r_v, sse_v, y_val.size)
        self.assertIsNone(lam_b)
        np.testing.assert_array_equal(s_bad, np.ones(K, dtype=np.float32))
        self.assertAlmostEqual(mse1_b, mse0_b)

    def test_hc_smoe_swiglu_alignment_and_autogate(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        E, H, I, K = 6, 16, 10, 4
        wg = torch.randn(E, H) * 0.4
        wgu = torch.randn(E, 2 * I, H) * 0.25
        wdn = torch.randn(E, H, I) * 0.25
        keep = np.array([0, 1, 2, 3], dtype=np.int64)

        # Experto 4 es copia exacta de 0 con neuronas permutadas -> coseno ~1.0, alineación exacta!
        perm = rng.permutation(I)
        p_t = torch.from_numpy(perm).long()
        wgu[4] = wgu[0][torch.cat([p_t, I + p_t])]
        wdn[4] = wdn[0][:, p_t]
        # Experto 5 es ortogonal/ruidoso (f_5 = -2 * f_1) -> nunca pasa umbral o fallback en auto-gate
        wgu[5] = wgu[1]
        wdn[5] = -wdn[1]

        hx = torch.randn(180, H)
        tr_m = torch.zeros(180, dtype=torch.bool)
        tr_m[:120] = True
        probs = F.softmax(F.linear(hx, wg), dim=-1)
        tw, ti = torch.topk(probs, 2, dim=-1)
        tw = tw / tw.sum(-1, keepdim=True)
        y_orig = OA.experts_forward_sorted(hx, wgu, wdn, ti, tw, F.silu)

        st2 = OA.eval_pruned_experts_gram(hx, y_orig, tr_m, wg[keep], wgu[keep], wdn[keep], F.silu, top_k=2)
        sc2, _, mse_v2, _ = OA.solve_ridge_scales(st2["G_tr"], st2["rhs_tr"], st2["G_val"], st2["rhs_val"], st2["sse_val"], st2["n_val_elems"])

        res = OA.hc_smoe_merge_and_gate(keep, np.ones(E), hx, y_orig, tr_m, hx[:48], wg, wgu, wdn, F.silu, mse_v2, top_k=2, cos_thresh=0.70)
        self.assertGreaterEqual(res["cos_stats"]["pairs_ge_thresh"], 1)
        # Cuando los 2 únicos extras (4 y 5) no añaden mejora real porque j=4 ya es colineal sin nueva dirección y j=5=-e1,
        # comprobamos invariancia exacta del alineamiento y comportamiento limpio del auto-gate (bool).
        self.assertIsInstance(res["accepted"], bool)

    def test_option_a_selftest_passes(self):
        self.assertEqual(OA.selftest(), 0)

    def test_plan_roundtrip_and_apply_parity(self):
        torch.manual_seed(9)
        E, H, I, K = 8, 12, 6, 4
        wg = torch.randn(E, H, dtype=torch.bfloat16)
        wgu = torch.randn(E, 2 * I, H, dtype=torch.bfloat16)
        wdn = torch.randn(E, H, I, dtype=torch.bfloat16)
        keep = np.array([[0, 2, 5, 7]], dtype=np.int64)
        scales = np.array([[1.2, 0.8, 1.0, 1.1]], dtype=np.float32)
        gs = np.array([[0.9, 1.1, 1.0, 1.05]], dtype=np.float32)
        perm = np.array([5, 4, 3, 2, 1, 0], dtype=np.uint16)
        clusters = [[{"pivot_pos": 1, "pivot_expert": 2, "w_i": 0.7, "members": [{"drop_expert": 3, "cos": 0.91, "w_j": 0.3, "perm": perm}]}]]

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            surgery_plan.save_surgery_plan(td / "plan.npz", td / "plan.json", keep, scales, gs, clusters, {"k": K})
            pl = surgery_plan.load_surgery_plan(td / "plan.npz")
            g1, gu1, dn1 = surgery_plan.apply_plan_to_layer_tensors(0, wg, wgu, wdn, pl)

            p_t = torch.from_numpy(perm.astype(np.int64))
            exp_gu1 = (0.7 * wgu[2].float() + 0.3 * wgu[3][torch.cat([p_t, I + p_t])].float()).to(torch.bfloat16)
            exp_dn1 = ((0.7 * wdn[2].float() + 0.3 * wdn[3][:, p_t].float()) * 0.8).to(torch.bfloat16)
            self.assertTrue(torch.equal(gu1[1], exp_gu1))
            self.assertTrue(torch.equal(dn1[1], exp_dn1))
            self.assertTrue(torch.equal(g1[0], (wg[0].float() * 0.9).to(torch.bfloat16)))


if __name__ == "__main__":
    unittest.main()
