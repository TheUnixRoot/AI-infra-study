"""Gates 1-3 de la Fase B (estudiante KL-QAT de Gemma 4) sobre un GGUF SINTETICO diminuto, en CPU y en segundos.

El modelo sintetico ejercita lo que hace especial a Gemma 4: ventana SWA (T > ventana), KV compartido (capas 4-5 leen de 2 y 3), una capa global sin attn_v
(`k_eq_v`), PLE, softcap y `layer_output_scale`. Los pesos son aleatorios: NO hay ninguna cifra de calidad aqui, solo propiedades matematicas del estudiante."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "b3_2_gemma4_edge"))

import gguf  # noqa: E402

from gemma4_student import Gemma4Student, chunked_kl_ce, kl_ce_loss  # noqa: E402
from gemma4_ref import Gemma4Ref  # noqa: E402
from klqat_export import pq2_0_reference_roundtrip  # noqa: E402

V, E, L, NH, NKV, HD_S, HD_G, FF, NPLE, WIN = 512, 512, 6, 4, 1, 128, 256, 1024, 64, 16
IS_SWA = [1, 1, 1, 0, 1, 0]          # donantes: capa 2 (SWA) y capa 3 (global); capas 4 (SWA) y 5 (global) comparten KV (n_kv_shared = 2)
NSHARED = 2


def make_tiny_gguf(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(str(path), "gemma4")
    w.add_uint32("gemma4.block_count", L)
    w.add_uint32("gemma4.embedding_length", E)
    w.add_uint32("gemma4.attention.head_count", NH)
    w.add_uint32("gemma4.attention.head_count_kv", NKV)
    w.add_uint32("gemma4.feed_forward_length", FF)
    w.add_array("gemma4.attention.sliding_window_pattern", [bool(x) for x in IS_SWA])
    w.add_float32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_uint32("gemma4.attention.sliding_window", WIN)
    w.add_float32("gemma4.final_logit_softcapping", 30.0)
    w.add_uint32("gemma4.attention.key_length", HD_G)
    w.add_uint32("gemma4.attention.key_length_swa", HD_S)
    w.add_float32("gemma4.rope.freq_base", 1e6)
    w.add_float32("gemma4.rope.freq_base_swa", 1e4)
    w.add_uint32("gemma4.embedding_length_per_layer_input", NPLE)
    w.add_uint32("gemma4.attention.shared_kv_layers", NSHARED)

    def lin(out_f, in_f):
        return (rng.standard_normal((out_f, in_f)) / np.sqrt(in_f)).astype(np.float16)

    def norm(n):
        return (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    add = w.add_tensor
    add("token_embd.weight", lin(V, E))
    add("per_layer_token_embd.weight", lin(V, L * NPLE))
    add("per_layer_model_proj.weight", lin(L * NPLE, E))
    add("per_layer_proj_norm.weight", norm(NPLE))
    add("output_norm.weight", norm(E))
    add("rope_freqs.weight", np.linspace(1.0, 2.0, HD_G // 2).astype(np.float32))
    for il in range(L):
        hd = HD_S if IS_SWA[il] else HD_G
        p = f"blk.{il}."
        owns_kv = il < L - NSHARED
        add(p + "attn_norm.weight", norm(E))
        add(p + "attn_q.weight", lin(NH * hd, E))
        add(p + "attn_q_norm.weight", norm(hd))
        if owns_kv:
            add(p + "attn_k.weight", lin(NKV * hd, E))
            add(p + "attn_k_norm.weight", norm(hd))
            if il != 3:                      # la capa 3 (global, donante) no tiene attn_v: V = K cruda (`k_eq_v`)
                add(p + "attn_v.weight", lin(NKV * hd, E))
        add(p + "attn_output.weight", lin(E, NH * hd))
        add(p + "post_attention_norm.weight", norm(E))
        add(p + "ffn_norm.weight", norm(E))
        add(p + "ffn_gate.weight", lin(FF, E))
        add(p + "ffn_up.weight", lin(FF, E))
        add(p + "ffn_down.weight", lin(E, FF))
        add(p + "post_ffw_norm.weight", norm(E))
        add(p + "inp_gate.weight", lin(NPLE, E))
        add(p + "proj.weight", lin(E, NPLE))
        add(p + "post_norm.weight", norm(E))
        add(p + "layer_output_scale.weight", np.array([0.9], dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class DetachingKV(dict):
    """kv_store que corta el gradiente al LEER (para probar que el KV compartido de las capas 4-5 devuelve gradiente a los donantes)."""

    def __getitem__(self, k):
        a, b = super().__getitem__(k)
        return a.detach(), b.detach()


class TestGemma4Student(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(dir=str(ROOT / "b3_2_gemma4_edge" / ".tmp") if (ROOT / "b3_2_gemma4_edge" / ".tmp").exists() else None))
        cls.path = cls.tmp / "tiny.gguf"
        make_tiny_gguf(cls.path)
        rng = np.random.default_rng(1)
        cls.signs = {w: rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=w) for w in (512, 1024)}
        cls.tokens = torch.from_numpy(np.random.default_rng(2).integers(0, V, size=(2, 40))).long()   # 40 > ventana SWA (16)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_topology_of_the_synthetic_model_is_what_we_claim(self):
        ref = Gemma4Ref(self.path)
        self.assertEqual((ref.n_layer, ref.n_kv_shared, ref.has_ple), (L, NSHARED, True))
        self.assertEqual(ref.k_eq_v, [False, False, False, True, False, False])
        self.assertEqual((ref.kv_source(4), ref.kv_source(5)), (2, 3))
        self.assertGreater(self.tokens.shape[1], ref.n_swa)

    def test_gate1_unquantized_student_equals_the_validated_reference(self):
        ref = Gemma4Ref(self.path)
        want = ref.forward(self.tokens)                                           # [2, 40, V], con softcap
        st = Gemma4Student.from_original(self.path, self.signs, quant=False)
        with torch.no_grad():
            got = st.logits(st.hidden_states(self.tokens))
        self.assertLess(float((got - want).abs().max()), 1e-3)                    # H ortogonal: solo ruido de coma flotante
        self.assertTrue(torch.isfinite(want).all())
        self.assertLessEqual(float(want.abs().max()), 30.0 + 1e-4)                # softcap activo

    def test_gate2_gradients_reach_every_trainable_tensor_and_cross_the_shared_kv(self):
        teacher = Gemma4Ref(self.path)
        st = Gemma4Student.from_original(self.path, self.signs, quant=True)
        labels = self.tokens[:, 1:].reshape(-1)

        def run(kv):
            for p in st.parameters():
                p.grad = None
            h = st.hidden_states(self.tokens, kv)
            with torch.no_grad():
                x, ple = teacher.embed(self.tokens)
                pos = torch.arange(self.tokens.shape[1])
                kvt = {}
                for il in range(L):
                    x = teacher.layer(il, x, None if ple is None else ple[:, :, il], pos, kvt)
                ht = teacher.rms(x, teacher.w("output_norm.weight"))
            loss, kl, ce = kl_ce_loss(h[:, :-1].reshape(-1, E), st.head_weight(), ht[:, :-1].reshape(-1, E), teacher.w("token_embd.weight"), labels,
                                      chunk=32, softcap=teacher.softcap)
            loss.backward()
            return float(loss), {n: p.grad.clone() for n, p in st.latents.items()}, {n: p.grad.clone() for n, p in st.scales.items()}

        loss, gl, gs = run(None)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(len(gl), len(st.latents))
        self.assertEqual(len(st.latents), 4 * 7 - 1 + 2 * 5)         # capas 0-3: q,k,v,o,gate,up,down (la 3 sin v) = 27; capas 4-5 (KV compartido): q,o,gate,up,down = 10
        for n in st.latents:
            self.assertTrue(torch.isfinite(gl[n]).all() and torch.isfinite(gs[n]).all(), n)
            self.assertGreater(float(gl[n].abs().sum()), 0.0, f"latente sin gradiente: {n}")
            self.assertGreater(float(gs[n].abs().sum()), 0.0, f"escala sin gradiente: {n}")      # el STE exacto da gradiente de escala > 0 incluso con el latente en los niveles
        _, gl_cut, _ = run(DetachingKV())
        donors = ["blk.2.attn_k.weight", "blk.2.attn_v.weight", "blk.3.attn_k.weight"]
        for n in donors:
            self.assertGreater(float((gl[n] - gl_cut[n]).abs().sum()), 0.0, f"el KV compartido NO devuelve gradiente a {n}")
        self.assertNotIn("blk.3.attn_v.weight", st.latents)                                       # k_eq_v: no hay V que entrenar

    def test_gate3_ste_levels_are_exactly_pq2_0(self):
        st = Gemma4Student.from_original(self.path, self.signs, quant=True)
        n = "blk.0.ffn_down.weight"
        # (a) latente ya ternario ({-d,0,+d}, el warm start): el STE y el port numpy de quantize_row_pq2_0_ref son IDENTICOS
        q, d = st.levels(n)
        w_t = (q.float().view(q.shape[0], -1, 128) * d[..., None]).view_as(q).half().float()
        with torch.no_grad():
            st.latents[n].copy_(w_t)
            st.scales[n].copy_(d)
        eff = st.effective_rot(n).detach().numpy()
        np.testing.assert_array_equal(eff, pq2_0_reference_roundtrip(w_t.numpy()))
        # (b) latente cualquiera con d = amax por grupo: coincide salvo empates de redondeo
        st2 = Gemma4Student.from_original(self.path, self.signs, quant=True)
        w0 = st2.latents[n].detach().numpy()
        mism = float(np.mean(st2.effective_rot(n).detach().numpy() != pq2_0_reference_roundtrip(w0)))
        self.assertLess(mism, 1e-3)
        qq = st2.levels(n)[0]
        self.assertTrue(set(torch.unique(qq).tolist()) <= {-1, 0, 1})

    def test_gate4_end_to_end_rotation_export_and_zero_leak(self):
        """Rota con el apply_hadamard REAL, lee los signos del GGUF, construye el estudiante, exporta y relee: todo coherente y sin fugas."""
        from apply_hadamard_gemma4 import apply_hadamard_gguf
        from gemma4_export import export_rotated_gguf, leak_check, pack_effective, student_pack
        from gemma4_student import read_signs
        from gguf_io import is_gemma4_decoder_linear
        rot = self.tmp / "tiny_rot.gguf"
        apply_hadamard_gguf(self.path, rot, "hadamard", None, 7, False)
        signs = read_signs(rot)
        self.assertEqual(sorted(signs), [512, 1024])
        rref = Gemma4Ref(rot)
        rot_tensors = {n: rref.w(n).numpy() for n in rref.tinfo if is_gemma4_decoder_linear(n)}
        # gate 1 con el camino real: estudiante desde el GGUF rotado (quant=False) == referencia original
        want = Gemma4Ref(self.path).forward(self.tokens)
        st0 = Gemma4Student(self.path, rot_tensors, signs, quant=False)
        with torch.no_grad():
            got = st0.logits(st0.hidden_states(self.tokens))
        # el GGUF rotado guarda los pesos en fp16: ruido de redondeo, no identidad. Mismo criterio que los gates reales de Gemma (coseno > 0,999, top-1 igual)
        cos = torch.nn.functional.cosine_similarity(got.reshape(-1, V), want.reshape(-1, V), dim=-1)
        self.assertGreater(float(cos.min()), 0.999)
        self.assertTrue(bool((got.argmax(-1) == want.argmax(-1)).all()))
        self.assertLess(float((got - want).abs().mean()), 0.02)
        # cuantizado: pack -> efectivo -> sin fugas -> GGUF rotado -> relectura
        st = Gemma4Student(self.path, rot_tensors, signs, quant=True)
        pack = student_pack(st)
        names = sorted(st.latents)
        eff = pack_effective(pack, names)
        for n in names:
            np.testing.assert_array_equal(eff[n], st.effective_rot(n).detach().numpy())      # el pack reproduce el estudiante bit a bit
        self.assertTrue(leak_check(eff)["zero_leak"])
        out = self.tmp / "tiny_export.gguf"
        export_rotated_gguf(eff, self.path, out, 7, None, self.tmp / "ex")
        back = Gemma4Ref(out)
        for n in names:
            np.testing.assert_array_equal(back.w(n).numpy(), eff[n].astype(np.float16).astype(np.float32))
        np.testing.assert_array_equal(back.w("token_embd.weight").numpy(), Gemma4Ref(self.path).w("token_embd.weight").numpy())   # protegidos intactos
        s2 = read_signs(out)
        for w in signs:
            np.testing.assert_array_equal(s2[w], signs[w])                                      # mismos signos: el estudiante y el GGUF hablan la misma base
        # el modelo exportado (des-rotado por el forward de referencia con los mismos signos) == el estudiante cuantizado
        st_back = Gemma4Student(self.path, {n: back.w(n).numpy() for n in names}, s2, quant=False)
        with torch.no_grad():
            a = st.logits(st.hidden_states(self.tokens))
            b = st_back.logits(st_back.hidden_states(self.tokens))
        self.assertLess(float((a - b).abs().max()), 1e-3)

    def test_export_refuses_a_different_rotation_basis(self):
        """El pack lleva la huella de los signos del entrenamiento: con otra semilla el exportador aborta (no escribe un modelo en la base equivocada)."""
        from apply_hadamard_gemma4 import apply_hadamard_gguf
        from gemma4_export import export_rotated_gguf, load_pack, pack_effective, save_student_pack
        from gemma4_student import read_signs
        from gguf_io import is_gemma4_decoder_linear
        rot = self.tmp / "tiny_rot9.gguf"
        apply_hadamard_gguf(self.path, rot, "hadamard", None, 9, False)
        rref = Gemma4Ref(rot)
        st = Gemma4Student(self.path, {n: rref.w(n).numpy() for n in rref.tinfo if is_gemma4_decoder_linear(n)}, read_signs(rot), quant=True)
        pk = self.tmp / "pack9.safetensors"
        save_student_pack(st, pk)
        pack, meta = load_pack(pk)
        self.assertEqual(meta["signs_sha256"], st.signs_sha)
        eff = pack_effective(pack, sorted(st.latents))
        with self.assertRaises(SystemExit):                                                   # semilla 8 != 9
            export_rotated_gguf(eff, self.path, self.tmp / "bad.gguf", 8, None, self.tmp / "ex2", expected_signs_sha=meta["signs_sha256"])
        self.assertFalse((self.tmp / "bad.gguf").exists())                                   # y no deja un fichero en la base equivocada
        export_rotated_gguf(eff, self.path, self.tmp / "good.gguf", 9, None, self.tmp / "ex3", expected_signs_sha=meta["signs_sha256"])
        self.assertTrue((self.tmp / "good.gguf").exists())

    def test_exporter_hardening_partial_pack_nan_bf16_and_block(self):
        from apply_hadamard_gemma4 import apply_hadamard_gguf
        from gemma4_export import check_pack_matches_original, leak_check, load_pack, save_student_pack
        from gemma4_student import read_signs, signs_sha256
        from gguf_io import is_gemma4_decoder_linear
        rot = self.tmp / "tiny_rot11.gguf"
        apply_hadamard_gguf(self.path, rot, "hadamard", None, 11, False)
        rref = Gemma4Ref(rot)
        rt = {n: rref.w(n).numpy() for n in rref.tinfo if is_gemma4_decoder_linear(n)}
        signs = read_signs(rot)
        st = Gemma4Student(self.path, rt, signs, quant=True)
        pk = self.tmp / "pack11.safetensors"
        save_student_pack(st, pk)
        pack, meta = load_pack(pk)
        self.assertEqual(len(check_pack_matches_original(pack, meta, self.path)), 37)
        partial = {k: v for k, v in pack.items() if not k.startswith("blk.5.ffn_down")}           # pack parcial: debe abortar, no exportar a medias
        with self.assertRaises(SystemExit):
            check_pack_matches_original(partial, meta, self.path)
        with self.assertRaises(SystemExit):
            check_pack_matches_original(pack, {**meta, "grid": "bf16"}, self.path)
        with self.assertRaises(NotImplementedError):                                                # latentes bf16: prohibidos (escalas fuera de la rejilla fp16)
            Gemma4Student(self.path, rt, signs, quant=True, latent_dtype=torch.bfloat16)
        self.assertNotEqual(signs_sha256(signs, 512), signs_sha256(signs, 256))                     # mismos signos, otro bloque: otra base
        ok = np.zeros((2, 256), dtype=np.float32)                                                   # grupo a cero + escala subnormal: ni fuga ni NaN
        ok[1, :128] = np.where(np.arange(128) % 2 == 0, 2.0 ** -20, 0.0)
        r = leak_check({"zero_and_subnormal": ok})
        self.assertEqual(r["groups_with_leak"], 0)
        self.assertTrue(np.isfinite(r["max_abs_roundtrip_diff"]))
        leaky = np.zeros((1, 128), dtype=np.float32)
        leaky[0, :64] = 1.0
        leaky[0, 64:96] = 0.5                                                                       # exacto en fp16 pero NO ternario (1.0 / 0.5 / 0): PQ2_0 lo cambiaria
        self.assertGreater(leak_check({"leaky": leaky})["groups_with_leak"], 0)
        off_grid = np.zeros((1, 128), dtype=np.float32)
        off_grid[0, :64] = 0.37                                                                     # no representable en fp16: el exportador se niega a darlo por bueno
        with self.assertRaises(AssertionError):
            leak_check({"off_grid": off_grid})

    def test_chunked_loss_matches_the_unchunked_reference(self):
        torch.manual_seed(0)
        hs, ht = torch.randn(50, 64), torch.randn(50, 64)
        Ws, Wt = torch.randn(300, 64), torch.randn(300, 64)
        y = torch.randint(0, 300, (50,))
        y[:7] = -100
        kl, ce = chunked_kl_ce(hs, Ws, ht, Wt, y, 2.0, chunk=16, softcap=30.0, grad_ckpt=False)
        ls, lt = torch.tanh(hs @ Ws.T / 30) * 30, torch.tanh(ht @ Wt.T / 30) * 30
        v = y != -100
        lps, lpt = torch.log_softmax(ls / 2, -1), torch.log_softmax(lt / 2, -1)
        kl_ref = (lps.exp() * (lps - lpt)).sum(-1)[v].mean()
        ce_ref = torch.nn.functional.cross_entropy(ls[v], y[v])
        self.assertAlmostEqual(float(kl), float(kl_ref), places=5)
        self.assertAlmostEqual(float(ce), float(ce_ref), places=5)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless((ROOT / "b3_2_gemma4_edge" / ".tmp" / "gemma_tok" / "tokenizer.json").exists(), "sin el tokenizer.json de google/gemma-4-E2B-it")
class TestGemma4DataProfile(unittest.TestCase):
    """El perfil de Gemma de klqat_data: especiales, plantilla oficial, BOS, separador. No toca el paquete de Qwen (se comprueba en el test de la 2B/4B)."""

    def test_profile_renders_tokenizes_and_packs_with_gemma_ids(self):
        import klqat_data as D
        import gemma4_data as G
        self.addCleanup(G.reset_profile)                                               # no contaminar a otros tests del mismo proceso
        G.apply_profile()
        G.apply_profile()                                                              # idempotente
        tok = D.HFTokenizer(ROOT / "b3_2_gemma4_edge" / ".tmp" / "gemma_tok" / "tokenizer.json")
        self.assertEqual(D.assert_special_tokens(tok)["eot_id"], 1)
        txt = D.ChatRenderer().render([{"role": "user", "content": "hola"}, {"role": "assistant", "content": "adios"}])
        self.assertTrue(txt.startswith("<bos><|turn>user\n") and txt.endswith("<turn|>\n"))
        ids = tok.encode_batch([txt])[0]
        self.assertEqual((ids[0], ids.count(105), ids.count(106)), (2, 2, 2))
        self.assertEqual(tok.encode_batch(["<bos>def f(): pass"])[0][0], 2)             # documentos de texto/codigo llevan BOS
        self.assertEqual(D.pack_rows.__defaults__, (1,))                                # separador de documentos = <eos>
        self.assertIn("<|turn>", D.SPECIAL_STRINGS)
        self.assertNotIn("<|im_start|>", D.SPECIAL_STRINGS)

    def test_reset_restores_the_qwen_constants(self):
        import klqat_data as D
        import gemma4_data as G
        before = (D.EOT_ID, D.SPECIAL_STRINGS, D.pack_rows.__defaults__, D.load_template.__defaults__)
        G.apply_profile()
        self.assertEqual(D.EOT_ID, 1)
        G.reset_profile()
        self.assertEqual((D.EOT_ID, D.SPECIAL_STRINGS, D.pack_rows.__defaults__, D.load_template.__defaults__), before)
        self.assertEqual(D.EOT_ID, 248044)
