"""Pruebas offline (CPU, segundos) del arnés de Exp002 con un Qwen3 diminuto de pesos aleatorios.

python -m unittest b3_10_prelude_merge/test_lab.py
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
import materialize  # noqa: E402

torch.set_num_threads(4)


def tiny(path: Path, duplicate: bool = False) -> torch.nn.Module:
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(hidden_size=64, num_hidden_layers=3, num_attention_heads=8, num_key_value_heads=2, head_dim=8, intermediate_size=96,
                      vocab_size=200, rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=False, attention_bias=False,
                      initializer_range=0.2)
    m = Qwen3ForCausalLM(cfg).eval()
    if duplicate:                                   # neuronas 64..95 copian a 0..31 y la cabeza 3 de cada grupo copia a la 0
        with torch.no_grad():
            for layer in m.model.layers:
                for w in (layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight):
                    w[64:96] = w[0:32]
                q = layer.self_attn.q_proj.weight
                for grp in range(2):
                    a, b = grp * 4, grp * 4 + 3
                    q[b * 8:(b + 1) * 8] = q[a * 8:(a + 1) * 8]
    m.save_pretrained(path, safe_serialization=True)
    return m


class Harness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self.tmp.name)
        self.ids = np.random.default_rng(1).integers(0, 200, (6, 64)).astype(np.int64)

    def tearDown(self):
        self.tmp.cleanup()

    def teacher(self, duplicate=False):
        m = tiny(self.dir, duplicate)
        return m, lab.Teacher(str(self.dir), "cpu")

    def test_identity_matches_hf(self):
        m, tc = self.teacher()
        with torch.inference_mode():
            hs = lab.final_hidden(tc, self.ids, [{"name": "profesor"}], None, log=lambda *_: None)
            ref = m.model(torch.from_numpy(self.ids)).last_hidden_state[:, 32:63].reshape(-1, 64)
        self.assertLess(float((hs[0] - ref).abs().max()), 1e-4)

    def test_score_matches_direct_computation(self):
        m, tc = self.teacher()
        variants = [{"name": "profesor"}, {"name": "atada", "head_src": "emb"}]
        with torch.inference_mode():
            hs = lab.final_hidden(tc, self.ids, variants, None, log=lambda *_: None)
            res = lab.score(tc, hs, variants, lab.targets_of(self.ids), np.arange(0, 100), log=lambda *_: None)
            lp = torch.log_softmax((hs[0] @ m.lm_head.weight.T).double(), 1)
            lq = torch.log_softmax((hs[1] @ m.model.embed_tokens.weight.T).double(), 1)
            kl = (lp.exp() * (lp - lq)).sum(1).numpy()
            lpk = torch.log_softmax((hs[0] @ m.lm_head.weight.T).double()[:, :100], 1)
            lqk = torch.log_softmax((hs[1] @ m.model.embed_tokens.weight.T).double()[:, :100], 1)
            klk = (lpk.exp() * (lpk - lqk)).sum(1).numpy()
        self.assertLess(np.abs(res[0]["kl"]).max(), 1e-9)
        self.assertLess(np.abs(res[1]["kl"] - kl).max(), 1e-5)          # logits en fp32
        self.assertLess(np.abs(res[1]["kl_kept"] - klk).max(), 1e-5)
        tgt = torch.from_numpy(lab.targets_of(self.ids))
        nll = -lp[torch.arange(len(tgt)), tgt].numpy()
        self.assertLess(np.abs(res[0]["nll"] - nll).max(), 1e-5)

    def test_zeroing_equals_physical_removal(self):
        m, tc = self.teacher()
        with torch.no_grad():
            small = torch.nn.ModuleList(m.model.layers)[0]
            x = torch.randn(10, 64)
            f = torch.nn.functional.silu(small.mlp.gate_proj(x)) * small.mlp.up_proj(x)
            keep = [i for i in range(96) if i not in (3, 7, 11)]
            phys = f[:, keep] @ small.mlp.down_proj.weight[:, keep].T
            down = small.mlp.down_proj.weight.clone()
            down[:, [3, 7, 11]] = 0
        self.assertLess(float((phys - f @ down.T).abs().max()), 1e-6)

    def test_merging_exact_duplicates_is_lossless_and_pruning_is_not(self):
        m, tc = self.teacher(duplicate=True)
        ids = np.random.default_rng(2).integers(0, 200, (8, 64)).astype(np.int64)
        with torch.inference_mode():
            plan, rep = lab.run_stats(tc, ids, keep_ffn=64, keep_chan=48, work=self.dir, log=lambda *_: None)
            variants = [{"name": "profesor"}, {"name": "ffn_f1", "ffn": "merge1"}, {"name": "ffn_fk", "ffn": "merge"}, {"name": "ffn_p", "ffn": "prune"},
                        {"name": "cab_f", "head": "merge"}, {"name": "cab_p", "head": "prune"}]
            hs = lab.final_hidden(tc, ids, variants, plan, log=lambda *_: None)
            res = lab.score(tc, hs, variants, lab.targets_of(ids), None, log=lambda *_: None)
        kl = {r["name"]: float(r["kl"].mean()) for r in res}
        self.assertLess(kl["ffn_f1"], 1e-4, kl)
        self.assertLess(kl["ffn_fk"], 1e-4, kl)
        self.assertLess(kl["cab_f"], 1e-4, kl)
        self.assertGreater(kl["ffn_p"], 10 * kl["ffn_f1"] + 1e-4, kl)
        self.assertGreater(kl["cab_p"], 10 * kl["cab_f"] + 1e-4, kl)
        self.assertLess(rep["layers"][0]["ffn"]["merge1_rho_mediana"], 1e-3)
        self.assertEqual(len(plan["layers"][0]["ffn"]["merge"]["b"]), 32)
        self.assertEqual([h["b"] // 4 for h in plan["layers"][0]["head"]["merge"]], [0, 1])

    def test_full_rank_channel_projection_is_identity(self):
        m, tc = self.teacher()
        with torch.inference_mode():
            plan, rep = lab.run_stats(tc, self.ids, keep_ffn=96, keep_chan=64, work=self.dir, log=lambda *_: None)
            variants = [{"name": "profesor"}, {"name": "pca", "chan": "merge"}, {"name": "masc", "chan": "prune"}]
            hs = lab.final_hidden(tc, self.ids, variants, plan, log=lambda *_: None)
        self.assertLess(float((hs[1] - hs[0]).abs().max()), 1e-3)
        self.assertLess(float((hs[2] - hs[0]).abs().max()), 1e-5)
        self.assertAlmostEqual(rep["chan"]["varianza_retenida_pca"], 1.0, places=6)


class LayerSkip(unittest.TestCase):
    def test_skip_variant_equals_model_without_that_layer(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            m = tiny(Path(d))
            tc = lab.Teacher(d, "cpu")
            ids = np.random.default_rng(3).integers(0, 200, (2, 64)).astype(np.int64)
            with torch.inference_mode():
                hs = lab.final_hidden(tc, ids, [{"name": "profesor"}, {"name": "s1", "skip": (1,)}, {"name": "s0", "skip": (0,)}], None, log=lambda *_: None)
                for i, drop in ((1, 1), (2, 0)):
                    m2 = tiny(Path(d))
                    del m2.model.layers[drop]
                    for j, layer in enumerate(m2.model.layers):
                        layer.self_attn.layer_idx = j
                    ref = m2.model(torch.from_numpy(ids)).last_hidden_state[:, 32:63].reshape(-1, 64)
                    self.assertLess(float((hs[i] - ref).abs().max()), 1e-4)


class Materialize(unittest.TestCase):
    """El alumno recortado físicamente da los mismos logits que la emulación que se mide en S1."""

    def run_case(self, ops, drop=(), tie="none", keep=None):
        from transformers import AutoModelForCausalLM
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            tiny(Path(d) / "t")
            tc = lab.Teacher(str(Path(d) / "t"), "cpu")
            vocab = np.arange(200) if keep is None else keep
            ids = np.random.default_rng(4).integers(0, len(vocab), (2, 64)).astype(np.int64)
            with torch.inference_mode():
                plan, _ = lab.run_stats(tc, np.random.default_rng(5).integers(0, 200, (6, 64)), 64, 48, Path(d), log=lambda *_: None)
                info = materialize.build(str(Path(d) / "t"), plan, Path(d) / "s", ops, list(drop), tie, keep)
                var = {"name": "v", **ops}
                variants = [{"name": "profesor"}, var]
                if drop:
                    self.assertEqual(ops, {})
                    variants = [{"name": "profesor"}, {"name": "v", "skip": (drop[0],)}]
                hs = lab.final_hidden(tc, vocab[ids], variants, plan, log=lambda *_: None)
                head = tc.t("lm_head.weight" if tie != "head" else "model.embed_tokens.weight")[torch.from_numpy(vocab)]
                emu = hs[1] @ head.T
                m = AutoModelForCausalLM.from_pretrained(Path(d) / "s", dtype=torch.float32).eval()
                phys = m(torch.from_numpy(ids)).logits[:, 32:63].reshape(-1, len(vocab))
        return info, float((phys - emu).abs().max()), float(emu.abs().max())

    def check(self, ops, **kw):
        info, err, scale = self.run_case(ops, **kw)
        self.assertLess(err, 0.02 * scale, (ops, kw, info))          # el alumno se guarda en bf16
        return info

    def test_ffn_and_heads(self):
        for kind in ("prune", "merge"):
            info = self.check({"ffn": kind, "head": kind})
            self.assertEqual((info["ffn"], info["heads"], info["kv"]), (64, 6, 2))

    def test_channels(self):
        for kind in ("prune", "merge"):
            info = self.check({"chan": kind})
            self.assertEqual(info["hidden"], 48)

    def test_everything_together(self):
        self.check({"ffn": "merge", "head": "merge", "chan": "merge"})

    def test_layer_drop(self):
        self.assertEqual(self.check({}, drop=(1,))["layers"], 2)

    def test_layer_drop_with_other_ops(self):
        from transformers import AutoModelForCausalLM
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            tiny(Path(d) / "t")
            tc = lab.Teacher(str(Path(d) / "t"), "cpu")
            ids = np.random.default_rng(6).integers(0, 200, (2, 64)).astype(np.int64)
            ops = {"ffn": "merge", "head": "merge", "chan": "merge"}
            with torch.inference_mode():
                plan, _ = lab.run_stats(tc, np.random.default_rng(5).integers(0, 200, (6, 64)), 64, 48, Path(d), log=lambda *_: None)
                materialize.build(str(Path(d) / "t"), plan, Path(d) / "s", ops, [1], "none")
                hs = lab.final_hidden(tc, ids, [{"name": "profesor"}, {"name": "v", **ops, "drop": [1]}], plan, log=lambda *_: None)
                emu = hs[1] @ tc.t("lm_head.weight").T
                m = AutoModelForCausalLM.from_pretrained(Path(d) / "s", dtype=torch.float32).eval()
                phys = m(torch.from_numpy(ids)).logits[:, 32:63].reshape(-1, 200)
        self.assertLess(float((phys - emu).abs().max()), 0.02 * float(emu.abs().max()))

    def test_vocab_subset_and_tie(self):
        info = self.check({}, tie="head", keep=np.arange(0, 200, 2))
        self.assertEqual(info["vocab"], 100)


class ChooseLayers(unittest.TestCase):
    def test_protections_and_order(self):
        kl = [0.0, 0.0, 0.5, 0.1, 0.1, 0.1, 0.4, 0.2, 0.0, 0.0]
        out = lab.choose_layers(kl, 3)
        self.assertEqual(out, [3, 4, 7])                      # 0,1,8,9 protegidas; 5 sería la tercera seguida
        with self.assertRaises(SystemExit):
            lab.choose_layers(kl, 6)


class Protected(unittest.TestCase):
    def test_protected_neurons_are_neither_removed_nor_partners(self):
        torch.manual_seed(0)
        F = torch.randn(200, 12)
        plans, _ = lab.ffn_plans(F.T @ F, torch.ones(12), 6, k_multi=3, protect=[2, 7])
        for name in ("prune", "merge1", "merge"):
            self.assertFalse({2, 7} & set(plans[name]["b"].tolist()), name)
            self.assertEqual(len(plans[name]["b"]), 6)
        for name in ("merge1", "merge"):
            self.assertFalse({2, 7} & set(plans[name]["A"].reshape(-1).tolist()), name)


class Selection(unittest.TestCase):
    def test_never_removes_both_twins(self):
        partners = [[2], [3], [0], [1]]                  # 0-2 y 1-3 son gemelas
        out = lab.pick_removals([0, 2, 1, 3], partners, 2)
        self.assertEqual(sorted(out), [0, 1])

    def test_falls_back_when_everything_is_protected(self):
        self.assertEqual(len(lab.pick_removals([0, 1], [[1], [0]], 2)), 2)


class Chunks(unittest.TestCase):
    def test_chunks_do_not_overlap(self):
        ids = list(range(10 * lab.CTX))
        c = lab.make_chunks(ids, 4)
        self.assertEqual(c.shape, (4, lab.CTX))
        self.assertEqual(len(set(c.reshape(-1).tolist())), 4 * lab.CTX)


if __name__ == "__main__":
    unittest.main()
