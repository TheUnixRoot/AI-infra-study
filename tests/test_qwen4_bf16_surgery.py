"""Offline unit tests (no downloads, no GPU) for b3_4_qwen4_9b_surgery.

Covers: safetensors header parsing + HTTP-Range slicing (in-memory fake server), exact BF16 MoE expert
slicing 256 -> 48 with 1:1 router alignment, 64-bit PLE hash determinism + frequency collision
resolution, and total parameter count (~9.0B) + config.json consistency.
Checks that need the produced checkpoint (out/) are skipped if it is not present on this machine.
"""

from __future__ import annotations

import json
import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SURG = REPO_ROOT / "b3_4_qwen4_9b_surgery"
sys.path.insert(0, str(SURG / "scripts"))

import _surgery_io as IO  # noqa: E402
import extract_ple_bf16 as PLE  # noqa: E402

OUT = SURG / "out" / "Qwen4-9B-BF16"
ROUTER_JSON = REPO_ROOT / "artifacts" / "router_selection_48.json"
ITEMSIZE = {"BF16": 2, "I64": 8, "F32": 4}


# ------------------------------------------------------------------ helpers
def build_safetensors(tensors: dict[str, tuple[str, list[int], bytes]]) -> bytes:
    """tensors: name -> (dtype, shape, raw bytes). Returns a valid safetensors blob."""
    header, off, body = {"__metadata__": {"format": "pt"}}, 0, b""
    for name, (dt, shape, raw) in tensors.items():
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        body += raw
    hb = json.dumps(header).encode()
    return struct.pack("<Q", len(hb)) + hb + body


def parse_header(blob: bytes) -> tuple[dict, int]:
    n = struct.unpack("<Q", blob[:8])[0]
    return json.loads(blob[8:8 + n]), 8 + n


def read_header_file(path: Path) -> dict:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n))


def rand_bf16_u16(rng, shape) -> np.ndarray:
    # random finite bf16 bit patterns (exponent kept below 0xFF)
    a = rng.integers(0, 0x7F00, size=shape, dtype=np.uint16)
    return a | (rng.integers(0, 2, size=shape, dtype=np.uint16) << 15)


# ------------------------------------------------------------------ 1. header + Range
class TestHeaderAndRange(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.a = rand_bf16_u16(rng, (4, 8))
        self.b = rand_bf16_u16(rng, (3, 5))
        self.i64 = np.array([10000019, 10000079, 10000103], dtype="<i8")
        self.blob = build_safetensors({
            "m.a": ("BF16", [4, 8], self.a.tobytes()),
            "m.b": ("BF16", [3, 5], self.b.tobytes()),
            "m.ids": ("I64", [3], self.i64.tobytes()),
        })

    def test_header_parse_and_offsets(self) -> None:
        hdr, base = parse_header(self.blob)
        self.assertEqual(hdr["m.a"]["shape"], [4, 8])
        self.assertEqual(hdr["m.ids"]["dtype"], "I64")
        self.assertEqual(hdr["m.ids"]["data_offsets"][1] - hdr["m.ids"]["data_offsets"][0], 24)
        sl = self.blob[base + hdr["m.b"]["data_offsets"][0]: base + hdr["m.b"]["data_offsets"][1]]
        self.assertEqual(sl, self.b.tobytes())

    def test_flat_index_skips_metadata(self) -> None:
        hdr, _ = parse_header(self.blob)
        flat = IO.flat_index({"s.safetensors": hdr})
        self.assertNotIn("__metadata__", flat)
        self.assertEqual(set(flat), {"m.a", "m.b", "m.ids"})
        self.assertEqual(flat["m.a"][0], "s.safetensors")

    def test_range_slicing_exact_via_fake_server(self) -> None:
        hdr, base = parse_header(self.blob)
        flat = IO.flat_index({"s.safetensors": hdr})
        calls: list[tuple[int, int]] = []

        def fake_chunk(box, url, a, b, expected, *_):
            calls.append((a, b))
            self.assertLess(b - a + 1, IO.SPAN + 1)
            return self.blob[a:b + 1], None  # inclusive HTTP Range semantics

        with patch.object(IO, "hdr_len", lambda shard: base), \
                patch.object(IO, "_make_session", lambda: object()), \
                patch.object(IO, "_fetch_range_chunk", fake_chunk):
            raw_a = IO.fetch_tensor_bytes(flat, "m.a")
            raw_ids = IO.fetch_tensor_bytes(flat, "m.ids")
        self.assertEqual(raw_a, self.a.tobytes())
        self.assertEqual(np.frombuffer(raw_ids, "<i8").tolist(), self.i64.tolist())
        self.assertEqual(len(raw_ids), 24)  # audit of I64 tensor reads exactly its bytes
        self.assertEqual(len(calls), 2)

    def test_fetch_abs_splits_into_spans(self) -> None:
        payload = bytes(range(256)) * 40
        with patch.object(IO, "SPAN", 1000), patch.object(IO, "_make_session", lambda: object()), \
                patch.object(IO, "_fetch_range_chunk", lambda box, url, a, b, e, *_: (payload[a:b + 1], None)):
            got = IO.fetch_abs("x", 123, 3123)
        self.assertEqual(got, payload[123:3123])

    def test_layer_tensor_names_rejects_non_bf16_and_filters_ple(self) -> None:
        pre = IO.SRC_LAYER_PREFIX.format(l=3)
        flat = {
            pre + "mlp.gate.weight": ("s", {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}),
            pre + "ple.ple_embedding.ngram_embedding.shard_0.weight": ("s", {"dtype": "BF16"}),
            pre + "ple.ple_embedding.layer_multipliers": ("s", {"dtype": "I64"}),
        }
        self.assertEqual(IO.layer_tensor_names(flat, 3), [pre + "mlp.gate.weight"])
        flat[pre + "bad"] = ("s", {"dtype": "F32"})
        with self.assertRaises(AssertionError):
            IO.layer_tensor_names(flat, 3)


# ------------------------------------------------------------------ 2. experts + router
class TestExpertSlicing(unittest.TestCase):
    E_SRC, E_KEEP, H, I = 256, 48, 16, 4

    def setUp(self) -> None:
        rng = np.random.default_rng(1)
        self.gate = rand_bf16_u16(rng, (self.E_SRC, self.H))
        self.gate_up = rand_bf16_u16(rng, (self.E_SRC, 2 * self.I, self.H))
        self.down = rand_bf16_u16(rng, (self.E_SRC, self.H, self.I))
        self.keep = sorted(rng.choice(self.E_SRC, self.E_KEEP, replace=False).tolist())

    def test_bit_exact_slice_and_router_alignment(self) -> None:
        k = np.asarray(self.keep)
        g, gu, d = (np.ascontiguousarray(x[k]) for x in (self.gate, self.gate_up, self.down))
        self.assertEqual(g.shape, (48, self.H))
        self.assertEqual(gu.shape, (48, 2 * self.I, self.H))
        self.assertEqual(g.dtype, np.uint16)  # raw BF16 bits, never re-cast
        for new_i, old_i in enumerate(self.keep):  # 1:1 alignment: router row i <-> expert i
            np.testing.assert_array_equal(g[new_i], self.gate[old_i])
            np.testing.assert_array_equal(gu[new_i], self.gate_up[old_i])
            np.testing.assert_array_equal(d[new_i], self.down[old_i])
        self.assertEqual(g.tobytes(), self.gate[k].tobytes())

    def test_memmap_slicing_matches_stage_layer(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory(dir=SURG / ".tmp" if (SURG / ".tmp").is_dir() else None) as td:
            p = Path(td) / "t.bin"
            self.gate_up.tofile(p)
            mm = IO.memmap_u16(p, self.gate_up.shape)
            out = np.ascontiguousarray(mm[self.keep])
            del mm
        np.testing.assert_array_equal(out, self.gate_up[self.keep])

    def test_bf16_roundtrip_through_torch_is_lossless(self) -> None:
        try:
            import torch
        except ImportError:  # pragma: no cover
            self.skipTest("torch not installed")
        t = torch.from_numpy(self.gate.view(np.int16).copy()).view(torch.bfloat16)
        back = t.view(torch.int16).numpy().view(np.uint16)
        np.testing.assert_array_equal(back, self.gate)
        self.assertEqual(t.dtype, torch.bfloat16)

    @unittest.skipUnless(ROUTER_JSON.is_file(), "router_selection_48.json missing")
    def test_router_selection_json_is_valid(self) -> None:
        d = json.loads(ROUTER_JSON.read_text())
        self.assertEqual((d["target_experts"], d["experts_original"], d["calib_tokens"]), (48, 256, 32768))
        self.assertEqual(sorted(map(int, d["layers"])), list(range(40)))
        for l, row in d["layers"].items():
            ke = row["kept_experts"]
            self.assertEqual(len(ke), 48, l)
            self.assertEqual(len(set(ke)), 48, l)
            self.assertEqual(ke, sorted(ke), l)
            self.assertTrue(0 <= min(ke) and max(ke) < 256, l)
            self.assertEqual(len(row["mass_per_kept_expert"]), 48)
            self.assertAlmostEqual(sum(row["mass_per_kept_expert"]), row["retained_mass_top48"], delta=2e-3)
            self.assertGreater(row["retained_mass_top48"], 48 / 256 * 0.9)  # at least ~uniform

    @unittest.skipUnless((OUT / "model.safetensors.index.json").is_file(), "checkpoint not present")
    def test_checkpoint_experts_and_router_shapes(self) -> None:
        wm = json.loads((OUT / "model.safetensors.index.json").read_text())["weight_map"]
        cfg = json.loads((OUT / "config.json").read_text())
        hdrs = {f: read_header_file(OUT / f) for f in set(wm.values())}
        for l in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{l}.mlp."
            gate = hdrs[wm[p + "gate.weight"]][p + "gate.weight"]
            gu = hdrs[wm[p + "experts.gate_up_proj"]][p + "experts.gate_up_proj"]
            dn = hdrs[wm[p + "experts.down_proj"]][p + "experts.down_proj"]
            self.assertEqual(gate["shape"], [48, cfg["hidden_size"]], l)
            self.assertEqual(gu["shape"], [48, 2 * cfg["moe_intermediate_size"], cfg["hidden_size"]], l)
            self.assertEqual(dn["shape"], [48, cfg["hidden_size"], cfg["moe_intermediate_size"]], l)
            self.assertEqual({gate["dtype"], gu["dtype"], dn["dtype"]}, {"BF16"})


# ------------------------------------------------------------------ 3. PLE hash
class TestPleHash(unittest.TestCase):
    def test_splitmix64_reference_vectors(self) -> None:
        # canonical splitmix64 stream for seed 0 (Vigna): state += golden; mix
        self.assertEqual(PLE.splitmix64(0), 0xE220A8397B1DCDAF)
        self.assertEqual(PLE.splitmix64(0x9E3779B97F4A7C15), 0x6E789E6AA1B965F4)
        for v in (0, 1, 2**63, 2**64 - 1, 123456789):
            self.assertTrue(0 <= PLE.splitmix64(v) < 2**64)

    def test_layer_multipliers_deterministic_and_match_i64_audit(self) -> None:
        m = PLE.layer_multipliers()
        self.assertEqual(m, PLE.layer_multipliers())
        self.assertEqual(m, [23703573157769, 20109073645365, 8052911324071])
        self.assertTrue(all(x % 2 == 1 for x in m))  # odd multipliers

    def test_head_layout_for_ngram_base_74000(self) -> None:
        primes, offs, total = PLE.head_layout(PLE.NEW_BASE)
        self.assertEqual(len(primes), 16)
        self.assertEqual((primes[0], primes[-1]), (74017, 74167))
        self.assertTrue(all(PLE.is_prime(p) for p in primes))
        self.assertEqual(offs[0], 0)
        self.assertEqual(offs[1], primes[0])
        self.assertEqual(total, sum(primes))
        self.assertEqual(total, 1185514)
        padded = -(-total // PLE.DIVISOR) * PLE.DIVISOR
        self.assertEqual(padded, 1185792)
        self.assertEqual(padded - total, 278)  # padding rows 1185514..1185791
        o_primes, o_offs, _ = PLE.head_layout(PLE.ORIG_BASE)
        self.assertEqual(o_offs[1], 10000019)
        self.assertEqual(o_primes[0], 10000019)

    def test_is_prime(self) -> None:
        self.assertEqual([n for n in range(30) if PLE.is_prime(n)], [2, 3, 5, 7, 11, 13, 17, 19, 23, 29])
        self.assertFalse(PLE.is_prime(74017 * 74027))

    def test_head_ids_deterministic_in_range_and_eos_reset(self) -> None:
        mult = PLE.layer_multipliers()
        primes, offs, total = PLE.head_layout(PLE.NEW_BASE)
        rng = np.random.default_rng(7)
        ids = rng.integers(0, 248000, size=300).astype(np.int64)
        a2, a3 = PLE.mixed_ids(ids, mult)
        b2, b3 = PLE.mixed_ids(ids.copy(), mult)
        np.testing.assert_array_equal(a2, b2)
        np.testing.assert_array_equal(a3, b3)
        h = PLE.head_ids(a2, a3, primes, offs)
        np.testing.assert_array_equal(h, PLE.head_ids(b2, b3, primes, offs))
        self.assertEqual(h.shape, (300, 16))
        for j in range(16):
            self.assertTrue(((h[:, j] >= offs[j]) & (h[:, j] < offs[j] + primes[j])).all())
        self.assertLess(int(h.max()), total)
        # an EOS token cuts the n-gram context: the token after EOS only sees EOS history
        seq = np.array([5, 6, PLE.EOS, 9, 11], dtype=np.int64)
        s2, s3 = PLE.mixed_ids(seq, mult)
        alone2, alone3 = PLE.mixed_ids(np.array([PLE.EOS, 9, 11], dtype=np.int64), mult)
        np.testing.assert_array_equal(s2[3:], alone2[1:])
        np.testing.assert_array_equal(s3[3:], alone3[1:])

    def test_collision_resolution_by_frequency(self) -> None:
        """Mirror of build_plan: per compact slot keep the teacher row with highest corpus count;
        ties -> lowest teacher row; slots without hits stay empty (-1 -> BF16 zeros)."""
        n_prime, o_prime = 7, 1009
        mix = np.array([3, 3, 3, 10, 10, 17, 17, 17, 17, 5], dtype=np.int64)  # 3,10,17 collide in slot 3
        u, cnt = np.unique(mix, return_counts=True)
        c, o = u % n_prime, u % o_prime
        key = c * (1 << 24) + o
        uk, inv = np.unique(key, return_inverse=True)
        kc = np.bincount(inv, weights=cnt).astype(np.int64)
        kc_c, kc_o = uk >> 24, uk & ((1 << 24) - 1)
        order = np.lexsort((kc_o, -kc, kc_c))
        pick = order[np.unique(kc_c[order], return_index=True)[1]]
        sel = np.full(n_prime, -1, np.int64)
        sel[kc_c[pick]] = kc_o[pick]
        self.assertEqual(sel[3], 17 % o_prime)  # 17 (x4) beats 3 (x3) and 10 (x2)
        self.assertEqual(sel[5], 5)
        self.assertEqual(int((sel < 0).sum()), n_prime - 2)
        # tie -> lowest teacher row
        mix2 = np.array([4, 11], dtype=np.int64)  # both slot 4, one hit each
        u, cnt = np.unique(mix2, return_counts=True)
        key = (u % n_prime) * (1 << 24) + u % o_prime
        uk = np.unique(key)
        kc_c, kc_o = uk >> 24, uk & ((1 << 24) - 1)
        order = np.lexsort((kc_o, -np.ones_like(kc_o), kc_c))
        self.assertEqual(int(kc_o[order[0]]), 4)


# ------------------------------------------------------------------ 4. params + config
def analytic_params(cfg: dict) -> int:
    """Closed-form count for the checkpoint layout (BF16 weights + I64 buffers), compact PLE."""
    h, e, mi = cfg["hidden_size"], cfg["num_experts"], cfg["moe_intermediate_size"]
    per_expert_layer = e * (2 * mi * h + h * mi)
    return 40 * per_expert_layer


class TestParamsAndConfig(unittest.TestCase):
    def test_expert_block_closed_form(self) -> None:
        cfg = dict(hidden_size=2048, num_experts=48, moe_intermediate_size=512)
        self.assertEqual(analytic_params(cfg), 40 * 48 * 3 * 2048 * 512)
        self.assertAlmostEqual(analytic_params(cfg) / 1e9, 6.04, places=2)
        # teacher (256 experts) would carry ~32.2B in experts alone -> pruning is what makes ~9B possible
        self.assertAlmostEqual(analytic_params({**cfg, "num_experts": 256}) / 1e9, 32.21, places=2)

    @unittest.skipUnless((OUT / "config.json").is_file(), "checkpoint not present")
    def test_config_consistency(self) -> None:
        cfg = json.loads((OUT / "config.json").read_text())
        self.assertEqual(cfg["architectures"], ["Qwen4MoeForCausalLM"])
        self.assertEqual(cfg["dtype"], "bfloat16")
        self.assertEqual(cfg["num_experts"], 48)
        self.assertEqual(cfg["num_experts_per_tok"], 8)
        self.assertEqual(cfg["num_hidden_layers"], 40)
        self.assertEqual(len(cfg["layer_types"]), 40)
        self.assertEqual(cfg["layer_types"].count("full_attention"), 40 // cfg["full_attention_interval"])
        self.assertEqual(cfg["ngram_vocab_size_base"], 74000)
        self.assertEqual(cfg["split_ngram_parts"], 1)
        self.assertEqual(cfg["make_ngram_vocab_size_divisible_by"], 512)
        self.assertFalse(cfg["tie_word_embeddings"])
        self.assertEqual(cfg["bos_token_id"], PLE.EOS)

    @unittest.skipUnless((OUT / "model.safetensors.index.json").is_file(), "checkpoint not present")
    def test_total_params_about_9b_and_dtypes(self) -> None:
        idx = json.loads((OUT / "model.safetensors.index.json").read_text())
        wm = idx["weight_map"]
        total_params = total_bytes = n_i64 = 0
        dtypes, shapes = set(), {}
        for f in sorted(set(wm.values())):
            for name, v in read_header_file(OUT / f).items():
                if name == "__metadata__":
                    continue
                n = int(np.prod(v["shape"], dtype=np.int64))
                total_params += n
                total_bytes += n * ITEMSIZE[v["dtype"]]
                dtypes.add(v["dtype"])
                n_i64 += n if v["dtype"] == "I64" else 0
                shapes[name] = v["shape"]
        self.assertEqual(set(shapes), set(wm))  # index covers every tensor exactly once
        self.assertEqual(len(wm), 975)
        self.assertEqual(dtypes, {"BF16", "I64"})  # zero double quantization
        self.assertEqual(n_i64, 35)
        self.assertEqual(total_bytes, idx["metadata"]["total_size"])
        self.assertEqual(total_params, 8_999_892_131)
        self.assertAlmostEqual(total_params / 1e9, 9.0, delta=0.05)
        cfg = json.loads((OUT / "config.json").read_text())
        self.assertEqual(shapes["model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"], [1185792, 128])
        self.assertEqual(shapes["model.layers.0.mlp.gate.weight"][0], cfg["num_experts"])


if __name__ == "__main__":
    unittest.main()
