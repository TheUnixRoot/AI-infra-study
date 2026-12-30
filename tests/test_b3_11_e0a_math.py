"""B3.11 · E0a: matemáticas, ganchos y tubería con un modelo sintético diminuto (CPU, sin descargas).

Datos sintéticos: solo ejercitan el código. Se salta si no hay PyTorch.
Run: python3 -m unittest tests/test_b3_11_e0a_math.py -v
"""
import json
import os
import sys
import tempfile
import types
import unittest

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None

LAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "b3_11_e0a_state_mechanism")
sys.path.insert(0, LAB)


@unittest.skipIf(torch is None, "PyTorch no instalado")
class TestMath(unittest.TestCase):
    def setUp(self):
        import e0a_math as M
        self.M = M
        torch.manual_seed(0)

    def test_bf16_rne_matches_torch_and_ties_to_even(self):
        x = torch.randn(10000) * torch.logspace(-20, 20, 10000)
        ref = x.to(torch.bfloat16).to(torch.float32)
        self.assertTrue(torch.equal(self.M.bf16_rne(x), ref))
        one = torch.tensor([1.0 + 2 ** -8, 1.0 + 3 * 2 ** -8, -(1.0 + 2 ** -8)])
        out = self.M.bf16_rne(one).tolist()
        self.assertEqual(out, [1.0, 1.0 + 2 ** -6, -1.0])   # empate -> mantisa par
        self.assertTrue(torch.isnan(self.M.bf16_rne(torch.tensor([float("nan")]))).all())

    def _dense_A(self, k, beta, la):
        K = k.shape[-1]
        A = torch.exp(la) * torch.eye(K, dtype=torch.float64)
        for j in range(k.shape[0]):
            kj = k[j].double()
            A = (torch.eye(K, dtype=torch.float64) - beta[j].double() * torch.outer(kj, kj)) @ A
        return torch.linalg.matrix_norm(A, ord=2)

    def test_transition_norm_exact(self):
        K = 16
        for case in range(60):
            k = torch.randn(2, K)
            k = k / k.norm(dim=-1, keepdim=True)
            if case % 10 == 0:
                k[1] = k[0]                                   # colineales
            if case % 7 == 0:
                k = k * 1.2                                   # claves no unitarias: puede expandir (M1)
            beta = torch.rand(2) * 2.0
            la = torch.log(torch.rand(()) * 0.2 + 0.8)
            got = self.M.transition_norm(k[None], beta[None], la[None])[0]
            self.assertAlmostEqual(float(got), float(self._dense_A(k, beta, la)), places=4)
            if case % 7 != 0:
                self.assertLessEqual(float(got), 1.0 + 1e-5)  # unitarias y beta <= 2: nunca expande

    def test_delta_chunk_fp32_equals_reference(self):
        B, T, H, nh, K, V = 1, 150, 2, 2, 8, 6
        k = torch.nn.functional.normalize(torch.randn(B, T, H, nh, K), dim=-1)
        v = torch.randn(B, T, H, nh, V)
        la = torch.nn.functional.logsigmoid(torch.randn(B, T, H) + 3)
        beta = 1.5 * torch.sigmoid(torch.randn(B, T, H, nh))
        S0 = torch.randn(B, H, K, V) * 0.1
        S, _ = self.M.delta_chunk(k, v, la, beta, S0=S0, chunk=64)
        ref = self.M.reference_recurrence(k, v, la, beta, S0=S0)
        self.assertLess(float((S.double() - ref).abs().max()), 1e-4)
        Sb, _ = self.M.delta_chunk(k, v, la, beta, S0=S0, chunk=64, bf16=True)
        rel = float((Sb - S).norm() / S.norm())
        self.assertTrue(0 < rel < 0.05)                       # BF16 cambia algo, sin explotar

    def test_delta_chunk_outputs(self):
        B, T, H, R, nh, K, V = 1, 70, 2, 2, 2, 8, 8
        k = torch.nn.functional.normalize(torch.randn(B, T, H, nh, K), dim=-1)
        v = torch.randn(B, T, H, nh, V)
        q = torch.nn.functional.normalize(torch.randn(B, T, H * R, K), dim=-1)
        la = torch.nn.functional.logsigmoid(torch.randn(B, T, H) + 3)
        beta = torch.sigmoid(torch.randn(B, T, H, nh))
        _, o = self.M.delta_chunk(k, v, la, beta, q=q, chunk=32)
        S = torch.zeros(B, H, K, V, dtype=torch.float64)
        for t in range(T):
            S = torch.exp(la[:, t].double())[..., None, None] * S
            for j in range(nh):
                kt, vt = k[:, t, :, j].double(), v[:, t, :, j].double()
                Sk = torch.einsum("bhkv,bhk->bhv", S, kt)
                S = S + kt[..., :, None] * (beta[:, t, :, j].double()[..., None] * (vt - Sk))[..., None, :]
            ot = torch.einsum("bhkv,bhrk->bhrv", S, q[:, t].double().view(B, H, R, K)).reshape(B, H * R, V)
            self.assertLess(float((o[:, t].double() - ot).abs().max()), 1e-4)


# ------------------------------------------------------------------ modelo sintético con la forma de Brumby
def _fake_kernels(M):
    gdp = types.ModuleType("fake.gdp")
    gdn = types.ModuleType("fake.gdn")

    def gdp_forward(q, k, v, log_alpha, beta, scale=1.0, initial_state=None, chunk_size=64):
        S, o = M.delta_chunk(k, v, log_alpha, beta, S0=initial_state, q=q, chunk=chunk_size)
        return o * scale, S

    def gdn_forward(q, k, v, log_alpha, beta, scale=1.0, initial_state=None, chunk_size=64):
        S, o = M.delta_chunk(k.unsqueeze(3), v.unsqueeze(3), log_alpha, beta.unsqueeze(3), S0=initial_state, q=q,
                             chunk=chunk_size)
        return o * scale, S
    gdp.gdp_forward, gdn.gdn_forward = gdp_forward, gdn_forward
    return {"gdp": gdp, "gdn": gdn}


def _fake_model(kernels, n_layers=3, d=16, H=2, R=2, K=8, vocab=50):
    class GatedDeltaProductAttention(nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.idx = idx
            self.q, self.k, self.v = nn.Linear(d, H * R * K), nn.Linear(d, 2 * H * K), nn.Linear(d, 2 * H * K)
            self.a, self.b, self.o = nn.Linear(d, H), nn.Linear(d, 2 * H), nn.Linear(H * R * K, d)

        def forward(self, x, cache):
            B, T, _ = x.shape
            q = nn.functional.normalize(self.q(x).view(B, T, H * R, K), dim=-1)
            k = nn.functional.normalize(self.k(x).view(B, T, H, 2, K), dim=-1)
            v = self.v(x).view(B, T, H, 2, K)
            la = nn.functional.logsigmoid(self.a(x) + 3)
            beta = 1.5 * torch.sigmoid(self.b(x).view(B, T, H, 2))
            o, S = kernels["gdp"].gdp_forward(q, k, v, la, beta, 1.0, cache.gdp_states[self.idx], 64)
            cache.gdp_states[self.idx] = S
            return self.o(o.reshape(B, T, -1))

    class GatedDeltaNetAttention(GatedDeltaProductAttention):
        def forward(self, x, cache):
            B, T, _ = x.shape
            q = nn.functional.normalize(self.q(x).view(B, T, H * R, K), dim=-1)
            k = nn.functional.normalize(self.k(x).view(B, T, H, 2, K)[:, :, :, 0], dim=-1)
            v = self.v(x).view(B, T, H, 2, K)[:, :, :, 0]
            la = nn.functional.logsigmoid(self.a(x) + 3)
            beta = torch.sigmoid(self.b(x).view(B, T, H, 2)[..., 0])
            o, S = kernels["gdn"].gdn_forward(q, k, v, la, beta, 1.0, cache.gdn_states[self.idx], 64)
            cache.gdn_states[self.idx] = S
            return self.o(o.reshape(B, T, -1))

    class Softmaxish(nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.lin = nn.Linear(d, d)

        def forward(self, x, cache):
            return self.lin(x)

    class Layer(nn.Module):
        def __init__(self, attn):
            super().__init__()
            self.self_attn = attn

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            kinds = [GatedDeltaProductAttention, GatedDeltaNetAttention, Softmaxish]
            self.layers = nn.ModuleList([Layer(kinds[i % 3](i)) for i in range(n_layers)])

    class FakeLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()
            self.emb, self.head = nn.Embedding(vocab, d), nn.Linear(d, vocab)

        def forward(self, input_ids, past_key_values, use_cache=True, logits_to_keep=0):
            x = self.emb(input_ids)
            for layer in self.model.layers:
                x = x + 0.5 * layer.self_attn(x, past_key_values)
            logits = self.head(x)
            return types.SimpleNamespace(logits=logits[:, -logits_to_keep:] if logits_to_keep else logits)

    def make_cache():
        return types.SimpleNamespace(gdp_states=[None] * n_layers, gdn_states=[None] * n_layers)
    torch.manual_seed(1)
    return FakeLM().eval(), make_cache


@unittest.skipIf(torch is None, "PyTorch no instalado")
class TestHooksAndPipeline(unittest.TestCase):
    def setUp(self):
        import e0a_math as M
        import e0a_run as RUN
        self.M, self.RUN = M, RUN
        self.kernels = _fake_kernels(M)
        self.model, self.make_cache = _fake_model(self.kernels)

    def test_hooks_do_not_change_logits(self):
        ids = torch.randint(0, 50, (1, 130))
        ref = self.model(ids, self.make_cache()).logits
        handles = self.RUN.install_hooks(self.model, self.kernels)
        try:
            self.RUN.CTX.stats, self.RUN.CTX.shadow = self.M.HeadStats(), {}
            got = self.model(ids, self.make_cache()).logits
        finally:
            self.RUN.CTX.stats, self.RUN.CTX.shadow = None, None
            self.RUN.uninstall_hooks(handles, self.kernels)
        self.assertEqual(float((got - ref).abs().max()), 0.0)
        self.assertFalse(hasattr(self.kernels["gdp"].gdp_forward, "__wrapped_e0a__"))

    def test_validate_on_fake_model(self):
        handles = self.RUN.install_hooks(self.model, self.kernels)
        try:
            rep = self.RUN.validate(self.model, self.make_cache, torch.randint(0, 50, (256,)).tolist(), "cpu")
        finally:
            self.RUN.uninstall_hooks(handles, self.kernels)
        self.assertTrue(rep["ok"], rep)

    def test_pipeline_feeds_the_analyzer(self):
        import e0a_analyze as E
        lengths, seg = [64, 128, 192], 64
        handles = self.RUN.install_hooks(self.model, self.kernels)
        lines = []
        try:
            for name in ("gdn", "gdp_v1", "gdp_v2"):
                for filler in ("R", "N"):
                    for seed in range(2):
                        g = torch.Generator().manual_seed(seed + (0 if filler == "R" else 100))
                        base = torch.randint(0, 50, (12,), generator=g).tolist()
                        ctx = (base * 20)[:192] if filler == "R" else torch.randint(0, 50, (192,), generator=g).tolist()
                        res = self.RUN.run_sequence(self.model, self.make_cache, ctx, [1, 2], [3, 4], lengths, seg,
                                                    "cpu", log=lambda *_: None)
                        lines += self.RUN.records(name, filler, seed, lengths, seg, res)
        finally:
            self.RUN.uninstall_hooks(handles, self.kernels)
        rec = lines[0]
        self.assertEqual(set(rec), {"model", "filler", "length", "seq", "layer", "head", "norm_trace", "max_A2",
                                    "cos12_median", "alpha_mean", "v_norm_mean", "frac_beta_gt_1_9", "delta_bf16"})
        self.assertTrue(all(r["max_A2"] <= 1.0 + 1e-4 for r in lines))
        old = (E.LENGTHS, E.L_MAX, E.L_MID)
        E.LENGTHS, E.L_MAX, E.L_MID = tuple(lengths), 192, 128
        try:
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, "heads.jsonl")
                with open(p, "w") as fh:
                    fh.write("".join(json.dumps(r) + "\n" for r in lines))
                out = E.analyze(E.load_jsonl(p))
        finally:
            E.LENGTHS, E.L_MAX, E.L_MID = old
        self.assertEqual(out["verdict"], "OK", out.get("validity_problems"))
        self.assertIn("E0b_arms", out)


class TestFetchNatural(unittest.TestCase):
    def test_undo_wikitext_separators(self):
        import fetch_natural as F
        got = F.to_text([" = Title = \n", " a 1 @,@ 000 m @-@ long , 3 @.@ 5 km \n"])
        self.assertEqual(got, " = Title = \n a 1,000 m-long , 3.5 km \n")


@unittest.skipIf(torch is None, "PyTorch no instalado")
class TestTasks(unittest.TestCase):
    def test_lengths_and_prefix(self):
        import e0a_tasks as T

        class CharTok:
            def __call__(self, s, add_special_tokens=False):
                return {"input_ids": [ord(c) % 1000 for c in s]}
        tok = CharTok()
        ctx, q, a, key = T.build(tok, "R", 2048, seed=0)
        self.assertEqual(len(ctx), 2048)
        self.assertEqual(a, [ord(c) for c in f" {key}"])
        ctx2, *_ = T.build(tok, "R", 1024, seed=0)
        self.assertEqual(ctx[:1024], ctx2)                    # las longitudes cortas son prefijos
        n_ctx, *_ = T.build(tok, "N", 1024, seed=1, natural_text="lorem ipsum dolor " * 400)
        self.assertEqual(len(n_ctx), 1024)


if __name__ == "__main__":
    unittest.main()
