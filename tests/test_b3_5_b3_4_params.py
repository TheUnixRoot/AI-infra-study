"""B3.5 · Regresión de la parametrización de los scripts de b3_4 (offline, CPU, sin pesos).

Los parámetros nuevos (`--base`/`--tau`, `--k`, `--keep-json`, `--domains`, C5) no pueden cambiar nada con sus valores por
defecto: se compara con el código de b3_4 tal como estaba antes del cambio (commit de referencia en git) sobre datos sintéticos.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "b3_4_qwen4_9b_surgery" / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(REPO_ROOT / "b3_5_qwen4_ladder"))
REF = "7557f9e"  # main antes de parametrizar (b3_4 publicado)


def _load_ref(name: str, tmp: Path):
    """Importa la versión de referencia de un script de b3_4 desde git (o None si no hay historial)."""
    try:
        src = subprocess.run(["git", "show", f"{REF}:b3_4_qwen4_9b_surgery/scripts/{name}.py"], cwd=REPO_ROOT,
                             capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    f = tmp / f"_ref_{name}.py"
    f.write_bytes(src)
    spec = importlib.util.spec_from_file_location(f"_ref_{name}", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ref_pick(mix, n_prime, o_prime):
    """Algoritmo inline de build_plan en b3_4 (una cabeza), copiado literalmente."""
    u, cnt = np.unique(mix, return_counts=True)
    c = u % n_prime
    o = u % o_prime
    key = c.astype(np.int64) * (1 << 24) + o
    uk, inv = np.unique(key, return_inverse=True)
    kc = np.bincount(inv, weights=cnt).astype(np.int64)
    kc_c, kc_o = uk >> 24, uk & ((1 << 24) - 1)
    order = np.lexsort((kc_o, -kc, kc_c))
    first = np.unique(kc_c[order], return_index=True)[1]
    pick = order[first]
    tot = np.bincount(kc_c, weights=kc, minlength=n_prime).astype(np.int64)
    return kc_c[pick], kc_o[pick], tot


class ExtractPleParams(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import extract_ple_v2 as P
        cls.P = P

    def test_defaults_keep_b3_4_paths(self):
        P = self.P
        P.configure()
        self.assertEqual((P.NEW_BASE, P.TAU, P.out_suffix()), (74_000, 1, ""))
        self.assertEqual(P.CKPT.name, "ple_stream_ckpt_v2")

    def test_non_default_paths_do_not_clobber(self):
        P = self.P
        try:
            P.configure(250_000, 2)
            self.assertEqual(P.CKPT.name, "ple_stream_ckpt_v2_b250000_t2")
        finally:
            P.configure()

    def test_layout_matches_contract_audit(self):
        audit = json.loads((SCRIPTS.parent / "contract_audit.json").read_text(encoding="utf-8"))
        lay = audit["config_contract"]["ple_compact_layout"]
        primes, offs, tot = self.P.head_layout(74_000)
        self.assertEqual((primes, offs, tot), (lay["head_vocab_sizes"], lay["head_offsets"], lay["raw_rows"]))

    def test_pick_slots_tau1_is_bit_exact(self):
        rng = np.random.default_rng(0)
        for n_prime, o_prime in ((101, 10_007), (74_017, 10_000_019)):
            mix = rng.integers(0, 2**40, size=50_000) % (o_prime * 37)
            mix = np.concatenate([mix, mix[:5_000], mix[:500]])          # repeticiones -> conteos > 1
            got = self.P.pick_slots(mix, n_prime, o_prime, 1)
            ref = _ref_pick(mix, n_prime, o_prime)
            for g, r in zip(got, ref):
                np.testing.assert_array_equal(g, r)

    def test_tau_filters_rare_rows(self):
        rng = np.random.default_rng(1)
        mix = np.concatenate([rng.integers(0, 10**9, size=20_000), np.repeat(np.arange(50), 3)])
        c1, o1, t1, w1 = self.P.pick_slots(mix, 997, 1_000_003, 1)
        c3, o3, t3, w3 = self.P.pick_slots(mix, 997, 1_000_003, 3)
        self.assertTrue((w3 >= 3).all())                           # criterio: count(slot, ganador) >= tau
        self.assertTrue((w1 <= t1[c1]).all())
        np.testing.assert_array_equal(t1, t3)                      # las apariciones por slot no cambian
        self.assertLess(c3.size, c1.size)
        self.assertTrue(set(zip(c3.tolist(), o3.tolist())) <= set(zip(c1.tolist(), o1.tolist())))

    def test_head_layout_rows_about_16_base(self):
        for b in (74_000, 250_000):
            self.assertLess(abs(self.P.head_layout(b)[2] / (16 * b) - 1.0), 0.01)


class E1SelectParams(unittest.TestCase):
    def _stats(self, d: Path, doms: list[str], seed: int, with_domains: bool):
        rng = np.random.default_rng(seed)
        pop = rng.dirichlet(np.ones(256) * 0.3, size=len(doms))
        for l in range(3):
            hits = np.stack([rng.multinomial(160_000, pop[i]) for i in range(len(doms))]).astype(float)
            reap = hits * rng.uniform(0.5, 2.0, size=(1, 256))
            mass = np.stack([rng.multinomial(20_000, np.ones(256) / 256) for _ in doms]).astype(float)
            t8 = np.stack([rng.choice(256, size=(64, 8), p=pop[0]) for _ in range(16)]).astype(np.int16)
            extra = {"domains": np.asarray(doms)} if with_domains else {}
            np.savez(d / f"layer_{l:02d}.npz", hits=hits, gsum=hits / 8, reap=reap, fnorm=hits, mass=mass,
                     tokens=np.full(len(doms), 20_000.0), eval_top8=t8, **extra)

    def test_k48_identical_to_b3_4(self):
        import e1_select_v2 as E
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            ref = _load_ref("e1_select_v2", t)
            if ref is None:
                self.skipTest("sin historial git")
            (t / "new").mkdir(); (t / "old").mkdir()
            self._stats(t, E.DOMS, 0, False)
            ev = ["en", "es", "code", "think"] * 4
            out_new = E.run(t, ev, None, t / "new")
            out_old = ref.run(t, ev, None, t / "old")
            self.assertEqual(out_new, out_old)
            for f in sorted((t / "old").glob("keep_*.json")):
                self.assertEqual(f.read_bytes(), (t / "new" / f.name).read_bytes(), f.name)

    def test_c5_with_backbone_k128(self):
        import e1_select_v2 as E
        from ladder.select_c5 import select_c5_all_layers
        doms = ["NUTRICION", "DEPORTE", "SALUD", "FINANZAS", "LEGAL", "CODIFICACION", "CIENCIA", "ESCRITURA", E.BACKBONE]
        k0 = E.K
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            self._stats(t, doms, 3, True)
            try:
                E.K = 128
                out = E.run(t, ["en"] * 16, None, t)
            finally:
                E.K = k0
            self.assertIn("C5", out["criteria"])
            self.assertEqual(out["k"], 128)
            keep = json.loads((t / "keep_C5.json").read_text(encoding="utf-8"))
            S = E.load(t)
            exp = select_c5_all_layers(S["reap"][:, :-1], S["reap"][:, -1], S["hits"][:, -1], 128, alpha=E.ALPHA)
            self.assertEqual(keep["layers"], exp)


class SensorAndSurgeryParams(unittest.TestCase):
    def test_sensor3_k48_identical(self):
        try:
            import surgery_sensors as SS
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"surgery_sensors no importable: {e}")
        with tempfile.TemporaryDirectory() as t:
            ref = _load_ref("surgery_sensors", Path(t))
            if ref is None:
                self.skipTest("sin historial git")
            rng = np.random.default_rng(5)
            trk_new, trk_old = SS.Sensor3SplitHalfTracker(2, 256, 8), ref.Sensor3SplitHalfTracker(2, 256, 8)
            for trk in (trk_new, trk_old):
                trk.mass_a[0] = np.random.default_rng(6).random(256)
                trk.mass_b[0] = np.random.default_rng(7).random(256)
            keep = sorted(rng.choice(256, 48, replace=False).tolist())
            self.assertEqual(trk_new.finalize_layer(0, keep), trk_old.finalize_layer(0, keep))
            self.assertEqual(len(trk_new.finalize_layer(0, list(range(128)))), len(trk_old.finalize_layer(0, keep)))

    def test_surgery_configure(self):
        try:
            import stream_surgery_bf16 as S
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"stream_surgery_bf16 no importable: {e}")
        base_paths = (S.OUT, S.STATE_P, S.SEL_JSON, S.PLE_BIN)
        S.configure()
        self.assertEqual((S.TARGET_K, S.PLE_BASE, S.ple_rows()), (48, 74_000, 1_185_792))
        self.assertEqual((S.OUT, S.STATE_P, S.SEL_JSON, S.PLE_BIN), base_paths)
        self.assertEqual(S.ple_layout(74_000)[3], 1_185_792)
        with tempfile.TemporaryDirectory() as t:
            kj = Path(t) / "keep_C5.json"
            kj.write_text(json.dumps({"k": 128, "layers": [list(range(128))] * 40}), encoding="utf-8")
            try:
                S.configure(128, keep_json=kj)
                self.assertNotEqual(S.STATE_P, base_paths[1])
                self.assertEqual(S.select_keep(3, np.zeros(256)), list(range(128)))
                self.assertIn("k128", S.OUT.name)
                with self.assertRaises(ValueError):
                    S.configure(144, keep_json=kj)
                with self.assertRaises(ValueError):
                    S.configure(128, ple_base=250_000)          # sin --ple-bin/--ple-minimap
            finally:
                S.configure()
            self.assertEqual((S.OUT, S.STATE_P, S.SEL_JSON, S.PLE_BIN), base_paths)


class LadderEvalOptimizations(unittest.TestCase):
    def test_precomputed_ple_bit_exact_with_memmap(self):
        import gc
        sys.path.insert(0, str(REPO_ROOT / "b3_5_qwen4_ladder" / "scripts"))
        sys.path.insert(0, str(REPO_ROOT / "b3_4_qwen4_9b_surgery" / "train"))
        import torch
        import ladder_eval as LE
        import stream_surgery_bf16 as S
        from tiny_model import tiny_config

        cfg = tiny_config()
        cfg.ple_embed_dim = 16 * 128
        base = 101
        _, _, _, padded = S.ple_layout(base)
        torch.manual_seed(7)
        raw_u16 = torch.randn((padded, 128), dtype=torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        with tempfile.TemporaryDirectory() as t:
            bp = Path(t) / "ple_test.bin"
            raw_u16.tofile(bp)
            ev_ids = torch.randint(0, cfg.vocab_size, (4, 16), dtype=torch.long)
            m_mem = LE.compact_embedding(cfg, bp, base, eval_ids=None)
            m_pre = LE.compact_embedding(cfg, bp, base, eval_ids=ev_ids)
            with torch.no_grad():
                out_mem = m_mem(ev_ids, cache=None)
                out_pre = m_pre(ev_ids, cache=None)
            if getattr(m_mem.ngram_embedding.mm, "_mmap", None) is not None:
                m_mem.ngram_embedding.mm._mmap.close()
            del m_mem
            gc.collect()
            self.assertTrue(torch.equal(out_mem, out_pre))
            self.assertEqual(m_pre.emb.dtype, torch.bfloat16)

    def test_build_layer_fp32_matches_b3_4_build_layer(self):
        sys.path.insert(0, str(REPO_ROOT / "b3_5_qwen4_ladder" / "scripts"))
        sys.path.insert(0, str(REPO_ROOT / "b3_4_qwen4_9b_surgery" / "train"))
        import torch
        import ladder_eval as LE
        import stream_surgery_bf16 as S
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer
        from tiny_model import tiny_config

        cfg = tiny_config()
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            for l in (0, 1):
                torch.manual_seed(l + 10)
                torch.set_default_dtype(torch.bfloat16)
                try:
                    src = Qwen4MoeTextDecoderLayer(cfg, l)
                finally:
                    torch.set_default_dtype(torch.float32)
                tensors = {}
                for idx, (k, p) in enumerate(src.named_parameters()):
                    if "ple_embedding." in k:
                        continue
                    fn = f"t{idx:03d}.bin"
                    arr = p.detach().contiguous().view(torch.int16).numpy().view(np.uint16)
                    arr.tofile(d / fn)
                    tensors[k] = {"file": fn, "shape": list(p.shape), "bytes": int(arr.nbytes)}
                man = {"layer": l, "complete": True, "tensors": tensors}
                h1, h2 = {"emb": None}, {"emb": None}
                l_ref = S.build_layer(cfg, l, man, d, torch.float32, h1)
                l_new = LE.build_layer_fp32(cfg, l, man, d, h2)
                for (k1, p1), (k2, p2) in zip(l_ref.named_parameters(), l_new.named_parameters()):
                    self.assertEqual(k1, k2)
                    self.assertTrue(torch.equal(p1, p2), k1)


if __name__ == "__main__":
    unittest.main()
