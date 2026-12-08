"""Forward de referencia del bloque MoE de Gemma 4 (Fase D) contra los modulos REALES de `transformers`, con pesos aleatorios minusculos en CPU.
No carga ningun peso del 26B-A4B: comprueba que `moe_ref.py` transcribe bien el router, los expertos y el bloque feed-forward, y la propiedad de la poda
(la renormalizacion del top-k hace que borrar expertos que ningun token elige no cambie la salida)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "b3_7_gemma4_moe_prune"))

import moe_ref as R  # noqa: E402

try:
    from transformers.models.gemma4 import modeling_gemma4 as HF
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    HAVE_HF = True
except Exception:  # noqa: BLE001
    HAVE_HF = False

H, I_DENSE, I_MOE, E, K = 64, 96, 32, 8, 3


@unittest.skipUnless(HAVE_HF, "transformers con Gemma 4 no disponible")
class TestMoeRef(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cfg = Gemma4TextConfig(hidden_size=H, intermediate_size=I_DENSE, moe_intermediate_size=I_MOE, num_experts=E, top_k_experts=K, enable_moe_block=True,
                               num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, global_head_dim=16,
                               hidden_size_per_layer_input=0, vocab_size=128, num_kv_shared_layers=0)
        cls.cfg = cfg
        cls.layer = HF.Gemma4TextDecoderLayer(cfg, 0).eval()
        with torch.no_grad():
            for n, p in cls.layer.named_parameters():
                if n.startswith("self_attn") or n.startswith("input_layernorm") or n.startswith("post_attention"):
                    continue
                if p.dim() == 1:
                    p.copy_(1.0 + 0.2 * torch.randn_like(p))              # normas, router.scale, per_expert_scale: valores no triviales
                else:
                    p.copy_(torch.randn_like(p) * (0.5 / p.shape[-1] ** 0.5))
        cls.eps = cfg.rms_norm_eps
        L = cls.layer
        cls.p = {"pre_ff_norm": L.pre_feedforward_layernorm.weight, "pre_ff_norm_2": L.pre_feedforward_layernorm_2.weight,
                 "post_ff_norm": L.post_feedforward_layernorm.weight, "post_ff_norm_1": L.post_feedforward_layernorm_1.weight,
                 "post_ff_norm_2": L.post_feedforward_layernorm_2.weight, "mlp_gate": L.mlp.gate_proj.weight, "mlp_up": L.mlp.up_proj.weight,
                 "mlp_down": L.mlp.down_proj.weight, "router_proj": L.router.proj.weight, "router_scale": L.router.scale,
                 "per_expert_scale": L.router.per_expert_scale, "gate_up": L.experts.gate_up_proj, "down": L.experts.down_proj}
        cls.p = {k: v.detach() for k, v in cls.p.items()}
        cls.x = torch.randn(2, 11, H)

    def hf_block(self, residual: torch.Tensor) -> torch.Tensor:
        """Las lineas 1381-1400 de `Gemma4TextDecoderLayer.forward`, con los submodulos reales."""
        L = self.layer
        with torch.no_grad():
            h = L.pre_feedforward_layernorm(residual)
            h = L.mlp(h)
            h1 = L.post_feedforward_layernorm_1(h)
            flat = residual.reshape(-1, residual.shape[-1])
            _, w, idx = L.router(flat)
            h2 = L.experts(L.pre_feedforward_layernorm_2(flat), idx, w).reshape(residual.shape)
            h2 = L.post_feedforward_layernorm_2(h2)
            return residual + L.post_feedforward_layernorm(h1 + h2)

    def test_router_matches_transformers(self):
        flat = self.x.reshape(-1, H)
        with torch.no_grad():
            hp, hw, hi = self.layer.router(flat)
        mp, mw, mi = R.router(flat, self.p["router_proj"], self.p["router_scale"], self.p["per_expert_scale"], K, self.eps)
        torch.testing.assert_close(mp, hp, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(mw, hw, atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.equal(mi, hi))

    def test_experts_match_transformers(self):
        flat = self.x.reshape(-1, H)
        with torch.no_grad():
            _, w, idx = self.layer.router(flat)
            want = self.layer.experts(flat, idx, w)
        got = R.experts(flat, idx, w, self.p["gate_up"], self.p["down"])
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)

    def test_whole_feedforward_block_matches_transformers(self):
        torch.testing.assert_close(R.moe_ffn_block(self.x, self.p, K, self.eps), self.hf_block(self.x), atol=1e-5, rtol=1e-4)

    def test_topk_weights_sum_to_the_per_expert_scale_mix(self):
        """Sin per_expert_scale (=1) los pesos suman 1 por token (renormalizacion solo entre los elegidos)."""
        flat = self.x.reshape(-1, H)
        _, w, _ = R.router(flat, self.p["router_proj"], self.p["router_scale"], torch.ones(E), K, self.eps)
        torch.testing.assert_close(w.sum(-1), torch.ones(flat.shape[0]), atol=1e-6, rtol=0)

    def test_pruning_unused_experts_changes_nothing_and_pruning_used_ones_does(self):
        flat = self.x.reshape(-1, H)
        _, _, idx = R.router(flat, self.p["router_proj"], self.p["router_scale"], self.p["per_expert_scale"], K, self.eps)
        used = torch.unique(idx)
        full = R.moe_ffn_block(self.x, self.p, K, self.eps)
        # se conservan TODOS los que algun token elige (aunque haya expertos ausentes): la salida es identica; hace falta que queden al menos K expertos
        keep = used if used.numel() >= K else torch.arange(K)
        same = R.moe_ffn_block(self.x, R.prune_layer(self.p, keep), K, self.eps)
        torch.testing.assert_close(same, full, atol=1e-5, rtol=1e-4)
        # quitar un experto que SI se usa cambia la salida
        drop = int(used[0])
        keep2 = torch.tensor([e for e in range(E) if e != drop])
        diff = R.moe_ffn_block(self.x, R.prune_layer(self.p, keep2), K, self.eps)
        self.assertGreater(float((diff - full).abs().max()), 1e-3)

    def test_prune_layer_slices_only_per_expert_tensors(self):
        keep = torch.tensor([1, 4, 6])
        q = R.prune_layer(self.p, keep)
        self.assertEqual(tuple(q["router_proj"].shape), (3, H))
        self.assertEqual(tuple(q["per_expert_scale"].shape), (3,))
        self.assertEqual(tuple(q["gate_up"].shape), (3, 2 * I_MOE, H))
        self.assertEqual(tuple(q["down"].shape), (3, H, I_MOE))
        self.assertIs(q["router_scale"], self.p["router_scale"])           # por canal, no por experto
        torch.testing.assert_close(q["gate_up"][1], self.p["gate_up"][4])


if __name__ == "__main__":
    unittest.main()
