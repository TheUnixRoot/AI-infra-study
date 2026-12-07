"""Offline CPU checks for the N3A-1 2B/4B handoff (no GPU, no Docker, no weights, no network).

Run: .venv\\Scripts\\python.exe -m unittest tests.test_n3a1_qat_handoff -v
"""
from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
B31 = ROOT / "b3_1_hadamard_bonsai"
if str(B31) not in sys.path:
    sys.path.insert(0, str(B31))

import gptq_ternary as gt  # noqa: E402
import n3a1_config as cfgmod  # noqa: E402
import n3a1_regression as reg  # noqa: E402

MIB = 1024 * 1024


class ConfigTable(unittest.TestCase):
    def test_dims_2b_4b_match_real_config(self):
        s2, s4 = cfgmod.get_size("2b"), cfgmod.get_size("4b")
        self.assertEqual((s2.hidden, s2.ffn, s2.n_layers, s2.n_full, s2.n_gdn), (2048, 6144, 24, 6, 18))
        self.assertEqual((s4.hidden, s4.ffn, s4.n_layers, s4.n_full, s4.n_gdn), (2560, 9216, 32, 8, 24))
        self.assertEqual((s2.n_head, s2.n_head_kv, s2.lin_k_heads, s2.lin_v_heads), (8, 2, 16, 16))
        self.assertEqual((s4.n_head, s4.n_head_kv, s4.lin_k_heads, s4.lin_v_heads), (16, 4, 16, 32))
        for s in (s2, s4):
            self.assertEqual((s.head_dim, s.vocab, s.conv_kernel, s.tied), (256, 248320, 4, True))
        self.assertFalse(s2.v_tiled_in_gguf)
        self.assertTrue(s4.v_tiled_in_gguf)

    def test_tensor_counts(self):
        c2 = cfgmod.inventory_counts(cfgmod.get_size("2b"))
        # 2B: quant log "[ 320/ 320]", README "151 PQ2_0 + 169 F32", "150 weight_names"
        self.assertEqual(c2, {"tensors_total": 320, "pq2_0_total": 151, "f32_total": 169, "hadamard_weight_names": 150})
        c4 = cfgmod.inventory_counts(cfgmod.get_size("4b"))
        self.assertEqual(c4["hadamard_weight_names"], 200)   # FASE0_REPORT: 24x3 + 8x4 + 32x3
        self.assertEqual(c4["tensors_total"], cfgmod.get_size("4b").expected_tensor_count)

    def test_f32_families_and_tied_head(self):
        for key in ("2b", "4b"):
            inv = {f["name"]: f for f in cfgmod.tensor_inventory(cfgmod.get_size(key))}
            for n in cfgmod.F32_FAMILIES:
                self.assertEqual(inv[n]["dtype"], "F32")
                self.assertFalse(inv[n]["folded"])
            self.assertEqual(inv["token_embd.weight"]["dtype"], "PQ2_0")
            self.assertNotIn("output.weight", inv)          # tied_output=True
        self.assertEqual(cfgmod.HADAMARD_VERSION, 2)
        self.assertEqual(cfgmod.HADAMARD_BLOCK, 512)
        self.assertIn("ssm_alpha=f32", cfgmod.LLAMA_QUANTIZE_FLAGS)

    def test_gdn_shapes_4b(self):
        s = cfgmod.get_size("4b")
        inv = {f["name"]: f for f in cfgmod.tensor_inventory(s)}
        self.assertEqual((inv["attn_qkv.weight"]["ne0"], inv["attn_qkv.weight"]["ne1"]), (2560, 8192))
        self.assertEqual(inv["ssm_out.weight"]["ne0"], 4096)
        self.assertEqual((inv["attn_q.weight"]["ne1"], inv["attn_k.weight"]["ne1"]), (8192, 1024))


class HadamardDivisibility(unittest.TestCase):
    def test_real_sizes_have_no_non_multiples(self):
        for key, widths in (("2b", [2048, 6144]), ("4b", [2560, 4096, 9216])):
            rep = cfgmod.hadamard_report(cfgmod.get_size(key))
            self.assertEqual(rep["folded_widths"], widths)           # 4B widths also in FASE0_REPORT
            self.assertEqual(rep["non_multiple_in_dims"], [])
            self.assertTrue(all(r["ok"] for r in rep["rows"]))
            self.assertIn("NO padding", rep["handling"])
            cfgmod.assert_hadamard_divisible(rep["folded_widths"])

    def test_non_multiple_is_reported_and_raises(self):
        bad = dataclasses.replace(cfgmod.get_size("2b"), hidden=2000)
        rep = cfgmod.hadamard_report(bad)
        self.assertEqual(rep["non_multiple_in_dims"], [2000])
        with self.assertRaises(ValueError):
            cfgmod.assert_hadamard_divisible([2048, 2000])
        # The silent hazard the guard exists for: view(-1, 512) succeeds on a non-divisible width.
        w = torch.zeros(512, 1000)
        self.assertEqual(w.view(-1, 512).shape, (1000, 512))

    def test_informational_dims_are_listed_not_hidden(self):
        info = cfgmod.hadamard_report(cfgmod.get_size("4b"))["other_dims_not_multiple_of_block"]
        self.assertIn(32, info)    # ssm_alpha/beta rows: F32, not folded
        self.assertIn(128, info)


class G128(unittest.TestCase):
    def test_grouping(self):
        for key in ("2b", "4b"):
            g = cfgmod.group_report(cfgmod.get_size(key))
            self.assertTrue(g["all_ok"])
            self.assertEqual(g["block_bytes"], 34)
            for f in g["families"]:
                self.assertEqual(f["groups_per_row"] * 128, f["in_dim"])
        bad = dataclasses.replace(cfgmod.get_size("2b"), hidden=2000)
        self.assertFalse(cfgmod.group_report(bad)["all_ok"])


class SizeEstimator(unittest.TestCase):
    def test_2b_matches_repo_log_and_readme(self):
        est = cfgmod.estimate_pq2_size_mib(cfgmod.get_size("2b"))
        # .build/logs/quant_N3A1_gptq.log: quant size = 482.86 MiB (independent check, analytic from dims)
        self.assertAlmostEqual(est["payload_mib"], 482.86, delta=0.01)
        # README: 493.3 MiB file (metadata term is calibrated on this pair, so this is a consistency check)
        self.assertAlmostEqual(est["file_mib"], 493.3, delta=0.05)
        self.assertAlmostEqual(est["bpw_payload"], 2.15, delta=0.01)

    def test_per_tensor_sizes_match_log(self):
        inv = {f["name"]: f for f in cfgmod.tensor_inventory(cfgmod.get_size("2b"))}
        self.assertAlmostEqual(cfgmod.tensor_bytes(inv["token_embd.weight"]) / MIB, 128.83, delta=0.01)
        self.assertAlmostEqual(cfgmod.tensor_bytes(inv["attn_q.weight"]) / MIB, 2.12, delta=0.01)
        self.assertAlmostEqual(cfgmod.tensor_bytes(inv["ffn_up.weight"]) / MIB, 3.19, delta=0.01)
        self.assertAlmostEqual(cfgmod.tensor_bytes(inv["ssm_alpha.weight"]) / MIB, 0.12, delta=0.01)

    def test_4b_estimate_sane(self):
        e2 = cfgmod.estimate_pq2_size_mib(cfgmod.get_size("2b"))
        e4 = cfgmod.estimate_pq2_size_mib(cfgmod.get_size("4b"))
        self.assertGreater(e4["file_mib"], 2 * e2["file_mib"])
        self.assertLess(e4["file_mib"], 3 * e2["file_mib"])
        self.assertAlmostEqual(e4["meta_mib"], e2["meta_mib"], delta=0.1)

    def test_reference_f16_overhead_cross_check(self):
        # F16 file 3600.8 vs llama-quantize "model size" 3590.34 -> ~10.46 MiB of metadata, same as PQ2_0's 10.44
        self.assertAlmostEqual(cfgmod.REF_2B_F16_FILE_MIB - cfgmod.REF_2B_F16_MODEL_SIZE_MIB, cfgmod.REF_2B_META_MIB, delta=0.05)


class Vram(unittest.TestCase):
    def test_components_sum_and_assumptions(self):
        e = cfgmod.estimate_vram_mib(cfgmod.get_size("4b"), ctx=2048)
        parts = e["weights_mib"] + e["kv_mib"] + e["recurrent_state_mib"] + e["compute_buffer_mib"] + e["cuda_context_mib"]
        self.assertAlmostEqual(parts, e["total_mib"], places=6)
        self.assertAlmostEqual(e["kv_mib"], 64.0, places=6)      # 8 layers * 2 * 4 heads * 256 * 2048 * 2 B
        self.assertAlmostEqual(cfgmod.estimate_vram_mib(cfgmod.get_size("2b"))["kv_mib"], 24.0, places=6)
        self.assertIn("ASSUMPTIONS", cfgmod.estimate_vram_mib.__doc__)

    def test_smaller_ubatch_lowers_estimate(self):
        s = cfgmod.get_size("4b")
        self.assertLess(cfgmod.estimate_vram_mib(s, n_ubatch=256)["total_mib"],
                        cfgmod.estimate_vram_mib(s, n_ubatch=512)["total_mib"])

    def test_check_structure_and_2b_fits(self):
        r = cfgmod.vram_check(cfgmod.get_size("2b"))
        self.assertTrue(r["fits_estimate"])
        self.assertIn("ESTIMATE ONLY", r["status"])
        r4 = cfgmod.vram_check(cfgmod.get_size("4b"), limit_gib=1.90, n_ubatch=256)
        self.assertEqual(r4["fits_estimate"], r4["total_gib"] <= 1.90)


class LeakGate(unittest.TestCase):
    def test_pass_fail(self):
        # README: N3 F16 58.3471 vs N3 PQ2_0 58.3700 -> +0.023
        r = cfgmod.leak_gate(58.3471, 58.3700)
        self.assertTrue(r.passed)
        self.assertAlmostEqual(r.leak, 0.0229, places=4)
        self.assertFalse(cfgmod.leak_gate(50.0, 50.15).passed)      # strict "<"
        self.assertTrue(cfgmod.leak_gate(50.0, 50.1499).passed)
        self.assertFalse(cfgmod.leak_gate(50.0, 49.5).passed)        # big negative = mismatched eval
        self.assertTrue(cfgmod.leak_gate(50.0, 50.2, max_leak=0.5).passed)

    def test_bad_inputs(self):
        for a, b in ((float("nan"), 1.0), (1.0, float("inf")), (-1.0, 1.0), (0.0, 1.0)):
            with self.assertRaises(ValueError):
                cfgmod.leak_gate(a, b)


class SpecialTokens(unittest.TestCase):
    def _vocab(self):
        v = [f"t{i}" for i in range(248320)]
        for k, t in cfgmod.SPECIAL_TOKENS.items():
            v[k] = t
        return v

    def test_vocab_ok_and_failures(self):
        self.assertEqual(sorted(cfgmod.SPECIAL_TOKENS), [248045, 248046, 248068, 248069])
        v = self._vocab()
        cfgmod.assert_special_tokens_in_vocab(v)
        cfgmod.assert_special_tokens_in_vocab([x.encode() for x in v])
        v[248068] = "<tool_call>"
        with self.assertRaises(AssertionError):
            cfgmod.assert_special_tokens_in_vocab(v)
        with self.assertRaises(AssertionError):
            cfgmod.assert_special_tokens_in_vocab(v[:1000])

    def test_calib_stream(self):
        ids = np.array([1, 248045, 5, 248046, 248068, 7, 248069], dtype=np.int32)
        counts = cfgmod.assert_special_tokens_in_calib(ids)
        self.assertTrue(all(c == 1 for c in counts.values()))
        with self.assertRaises(AssertionError):
            cfgmod.assert_special_tokens_in_calib(np.array([1, 2, 248045], dtype=np.int32))

    def test_real_4b_tokenizer_config_if_cached(self):
        p = B31 / ".tmp" / "n3a1_cfg" / "Qwen3.5-4B" / "tokenizer_config.json"
        if not p.is_file():
            self.skipTest("tokenizer_config.json not cached")
        dec = json.loads(p.read_text(encoding="utf-8"))["added_tokens_decoder"]
        for k, t in cfgmod.SPECIAL_TOKENS.items():
            self.assertEqual(dec[str(k)]["content"], t)


class GgufMeta(unittest.TestCase):
    def test_validate(self):
        s = cfgmod.get_size("2b")
        meta = {"qwen35.block_count": 24, "qwen35.embedding_length": 2048, "qwen35.feed_forward_length": 6144,
                "qwen35.attention.head_count": 8, "qwen35.attention.head_count_kv": 2,
                "qwen35.attention.key_length": 256, "qwen35.ssm.time_step_rank": 16, "qwen35.ssm.group_count": 16,
                "qwen35.ssm.state_size": 128, "qwen35.ssm.conv_kernel": 4, "qwen35.full_attention_interval": 4}
        self.assertEqual(cfgmod.validate_gguf_meta(meta, s), [])
        self.assertEqual(len(cfgmod.validate_gguf_meta(meta, cfgmod.get_size("4b"))) > 0, True)
        meta33 = dict(meta, **{"qwen35.block_count": 33})
        self.assertTrue(any("block_count" in m for m in cfgmod.validate_gguf_meta(meta33, s)))


class Regression2B(unittest.TestCase):
    """The default `2b` numeric path must be byte-for-byte what it was before parametrisation."""

    @classmethod
    def setUpClass(cls):
        cls.golden = json.loads((B31 / "n3a1_golden_2b.json").read_text(encoding="utf-8"))
        cls.now = reg.compute_fingerprint()

    def test_core_function_sources_unchanged(self):
        self.assertEqual(self.now["source"], self.golden["source"])

    def test_synthetic_tensor_outputs_identical(self):
        if self.now["torch"] != self.golden["torch"]:
            self.skipTest(f"golden captured with torch {self.golden['torch']}, running {self.now['torch']}")
        self.assertEqual(self.now["outputs"], self.golden["outputs"])

    def test_cli_defaults_2b_unchanged(self):
        seen = {}
        with mock.patch.object(gt, "run_gptq_pipeline", lambda a: seen.update(args=a)), \
                mock.patch.object(sys, "argv", ["gptq_ternary.py"]):
            gt.main()
        a = seen["args"]
        self.assertEqual(a.input, B31 / "models" / "Qwen3.5-2B-F16.gguf")
        self.assertEqual(a.output, B31 / "models" / "qwen3.5-2b-F16-N3-gptq.gguf")
        self.assertEqual((a.algo, a.block_size, a.calib_chunks, a.ctx, a.seed, a.damp), ("n3", 512, 64, 512, 42, 0.01))
        self.assertEqual((a.model_size, a.model_size_explicit), ("2b", False))

    def test_cli_4b_paths(self):
        seen = {}
        with mock.patch.object(gt, "run_gptq_pipeline", lambda a: seen.update(args=a)), \
                mock.patch.object(sys, "argv", ["gptq_ternary.py", "--model-size", "4b"]):
            gt.main()
        self.assertEqual(seen["args"].input.name, "Qwen3.5-4B-F16.gguf")
        self.assertEqual(seen["args"].output.name, "qwen3.5-4b-F16-N3A1-gptq.gguf")
        self.assertTrue(seen["args"].model_size_explicit)

    def test_calib_text_deterministic_and_size_independent(self):
        import prepare_n3a_calib as pc

        with tempfile.TemporaryDirectory(dir=str(B31 / ".tmp")) as td:
            with mock.patch.object(pc, "SCRIPT_DIR", Path(td)):
                self.assertEqual(pc.main([]), 0)
                base = (Path(td) / ".build" / "tmp" / "calib_n3a_chat.txt").read_bytes()
                self.assertEqual(pc.main(["--model-size", "2b"]), 0)
                self.assertEqual(pc.main(["--model-size", "4b"]), 0)
                p4 = Path(td) / ".build" / "tmp" / "calib_n3a_chat_4b.txt"
                self.assertEqual(p4.read_bytes(), base)
                man = json.loads(p4.with_suffix(".manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(man["model_size"], "4b")
                self.assertIn("248069", man["required_special_ids"])


class GdnVOrder(unittest.TestCase):
    """4B has 16 K heads / 32 V heads: the GGUF stores V heads tiled, HF stores them grouped."""

    N_EMBD, NK, NV, D, CONV, T = 24, 2, 4, 8, 4, 12

    def _perm_rows(self, w, n_heads, block=1):
        rep = self.NV // self.NK
        src = [k * rep + r for r in range(rep) for k in range(self.NK)]    # tiled position p -> grouped head
        idx = torch.cat([torch.arange(h * block, (h + 1) * block) for h in src])
        return w[idx], src

    def _run(self, v_order, weights):
        cfg = reg.make_cfg(self.N_EMBD, self.NK, self.NV, self.D, self.CONV)
        cfg.v_tiled = v_order == "tiled"
        cur = torch.randn(1, self.T, self.N_EMBD, generator=torch.Generator().manual_seed(3))
        cos, sin = gt.rope_cache(self.T, cfg.rot_dim, cfg.freq_base, torch.device("cpu"))
        return gt.compute_attn_core(0, cur, cfg, weights, cos, sin)

    def test_tiled_layout_is_equivalent_to_grouped(self):
        w = reg.tiny_gdn_weights(self.N_EMBD, self.NK, self.NV, self.D, self.CONV, seed=11)
        kd = self.NK * self.D
        out_g = self._run("grouped", w).view(1, self.T, self.NV, self.D)

        qkv, src = self._perm_rows(w["attn_qkv.weight"][2 * kd:], self.NV, self.D)
        conv_v, _ = self._perm_rows(w["ssm_conv1d.weight"][2 * kd:], self.NV, self.D)
        wt = dict(w)
        wt["attn_qkv.weight"] = torch.cat([w["attn_qkv.weight"][: 2 * kd], qkv])
        wt["ssm_conv1d.weight"] = torch.cat([w["ssm_conv1d.weight"][: 2 * kd], conv_v])
        wt["attn_gate.weight"] = self._perm_rows(w["attn_gate.weight"], self.NV, self.D)[0]
        for k in ("ssm_beta.weight", "ssm_alpha.weight", "ssm_dt.bias", "ssm_a"):
            wt[k] = self._perm_rows(w[k], self.NV)[0]

        out_t = self._run("tiled", wt).view(1, self.T, self.NV, self.D)
        for p, g in enumerate(src):
            self.assertTrue(torch.allclose(out_t[:, :, p], out_g[:, :, g], atol=1e-5), (p, g))
        # negative control: tiled weights read with the grouped (repeat_interleave) rule are wrong
        wrong = self._run("grouped", wt).view(1, self.T, self.NV, self.D)
        self.assertFalse(all(torch.allclose(wrong[:, :, p], out_g[:, :, g], atol=1e-5) for p, g in enumerate(src)))

    def test_config_auto_rule(self):
        self.assertTrue(reg.make_cfg(24, 2, 4, 8, 4).__class__ is gt.Qwen35Config)
        meta4 = {"qwen35.ssm.time_step_rank": 32, "qwen35.ssm.group_count": 16}
        meta2 = {"qwen35.ssm.time_step_rank": 16, "qwen35.ssm.group_count": 16}
        for meta, expected in ((meta4, True), (meta2, False)):
            full = {"qwen35.block_count": 4, "qwen35.embedding_length": 24, "qwen35.feed_forward_length": 96,
                    "qwen35.attention.head_count": 2, "qwen35.attention.head_count_kv": 1,
                    "qwen35.attention.key_length": 8, "qwen35.rope.dimension_count": 4, "qwen35.rope.freq_base": 1e4,
                    "qwen35.attention.layer_norm_rms_epsilon": 1e-6, "qwen35.ssm.conv_kernel": 4,
                    "qwen35.ssm.state_size": 8, "qwen35.full_attention_interval": 4, **meta}
            self.assertEqual(gt.Qwen35Config(full, v_order="auto").v_tiled, expected)
            self.assertFalse(gt.Qwen35Config(full).v_tiled)    # library default stays "grouped"


class Regression2BvsHead(unittest.TestCase):
    """Independent of the golden file: compare against git HEAD's pre-parametrisation gptq_ternary.py."""

    def test_outputs_identical_to_git_head(self):
        import subprocess
        try:
            subprocess.run(["git", "show", "HEAD:b3_1_hadamard_bonsai/gptq_ternary.py"], cwd=B31.parent,
                           check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("git HEAD not readable")
        import n3a1_head_equiv as he
        self.assertEqual(he.main(), 0)
if __name__ == "__main__":
    unittest.main()
