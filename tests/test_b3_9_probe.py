"""Partes puras de b3_9_long_context/modal_b9_probe.py (sin GPU ni red)."""
import importlib.util
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("modal_b9_probe", ROOT / "b3_9_long_context" / "modal_b9_probe.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
GATEWAY_VLLM = ROOT.parent / "topology-moe-gateway" / "serving" / "modal_vllm.py"


class TestProbe(unittest.TestCase):
    def test_cmd_flags(self):
        c = P.build_cmd("k", 32768, loras=["lora_finanzas_sft", "lora_ciencia"])
        self.assertEqual(c[c.index("--max-model-len") + 1], "32768")
        for f in ("--enable-prefix-caching", "--trust-remote-code", "--enable-lora"):
            self.assertIn(f, c)
        self.assertEqual(c[c.index("--quantization") + 1], "fp8")
        self.assertEqual(c[c.index("--gpu-memory-utilization") + 1], "0.90")
        self.assertEqual(c[c.index("--max-loras") + 1], "4")
        self.assertNotIn("--kv-cache-dtype", c)
        self.assertEqual(P.build_cmd("k", 131072, "fp8")[-2:], ["--kv-cache-dtype", "fp8"])

    @unittest.skipUnless(GATEWAY_VLLM.exists(), "gateway no clonado al lado")
    def test_same_flags_as_gateway(self):
        src = GATEWAY_VLLM.read_text(encoding="utf-8")
        for flag in ("--quantization", "--gpu-memory-utilization", "--enable-prefix-caching", "--limit-mm-per-prompt", "--trust-remote-code"):
            self.assertIn(f'"{flag}"', src)
        self.assertIn('"0.90"', src)
        self.assertIn(P.VLLM_IMAGE.split("@")[1], src)

    def test_kv_parse(self):
        self.assertEqual(P.parse_kv_tokens("INFO x GPU KV cache size: 218,453 tokens\n"), 218453)
        self.assertIsNone(P.parse_kv_tokens("nada"))

    def test_parity(self):
        a = [{"top1": "A", "top1_logprob": -0.1, "top": {"A": -0.1, "B": -2.0}}]
        b = [{"top1": "A", "top1_logprob": -0.15, "top": {"A": -0.15, "B": -2.0}}]
        r = P.parity(a, b)
        self.assertEqual(r["top1_agree"], 1.0)
        self.assertAlmostEqual(r["mean_abs_dlogprob"], 0.05)
        c = [{"top1": "B", "top1_logprob": -0.1, "top": {"B": -0.1, "C": -3.0}}]
        self.assertAlmostEqual(P.parity(a, c)["mean_abs_dlogprob"], 2.9)

    def test_lora_differs(self):
        base = {"1": -0.1}
        self.assertEqual(P.lora_differs({"base": base, "lora_finanzas_sft": {"1": -0.2}, "lora_ciencia": {"2": -0.1}}), 1)
        self.assertEqual(P.lora_differs({"base": base, "lora_finanzas_sft": base, "lora_ciencia": {"2": -0.1}}), 0)

    def test_measurements_keys_cover_phase2_gates(self):
        import json
        doc = json.loads((ROOT / "b3_9_long_context" / "gates.json").read_text(encoding="utf-8"))
        lat = {f"{l}.{a}": {"ttft_p95_s": 1.0, "itl_p50_ms": 30.0, "itl_p95_ms": 50.0} for l in ("8k", "16k", "32k") for a in ("base", "lora")}
        par = [{"top1": "A", "top1_logprob": -0.1, "top": {"A": -0.1}}]
        m = {"wname": "32k", "boot": {"cold_boot_s": 300.0, "kv_tokens": 200000}, "parity": par,
             "lora_top5": {"base": {"1": -0.1}, "lora_finanzas_sft": {"2": -0.1}, "lora_ciencia": {"3": -0.1}},
             "prefix": {"prefix_hit_ratio": 0.1, "ttft_hit_p95_s": 0.4}, "latency": lat}
        ref = {"boot": {"kv_tokens": 218453}, "parity": par}
        rs = [{"task_id": f"t{i}", "restored_from_snapshot": True, "nan": 0, "client_s": 20.0} for i in range(3)]
        meas = P.measurements(m, ref, rs)
        needed = [c["lhs"] for g in ("G2-BOOT", "G2-PARITY", "G2-LAT", "G2-PREFIX") for c in doc["gates"][g]["checks"]]
        self.assertEqual([k for k in needed if k not in meas], [])

    def test_retention_flag_and_fix(self):
        c = P.build_cmd("k", 32768, retention=2048)
        self.assertEqual(c[c.index("--prefix-cache-retention-interval") + 1], "2048")
        self.assertNotIn("--prefix-cache-retention-interval", P.build_cmd("k", 32768, retention=0))
        log = "ValueError: prefix_cache_retention_interval (2048) must be non-negative and a multiple of scheduler_block_size (528)."
        self.assertEqual(P.fix_retention(log, 2048), 2112)
        self.assertIsNone(P.fix_retention("otro error", 2048))

    def test_sched_variants_flags(self):
        for name, v in P.SCHED_VARIANTS.items():
            c = P.build_cmd("k", 65536, retention=v["retention"], extra=v["extra"] + P.MEASURE_FLAGS)
            self.assertIn("--enable-prompt-tokens-details", c, name)
            self.assertEqual(c.count("--max-model-len"), 1)
        self.assertIn("--long-prefill-token-threshold", P.SCHED_VARIANTS["fair"]["extra"])
        self.assertIsNone(P.SCHED_VARIANTS["junction"]["retention"])
        for name in ("fair-a2304", "fair-a4608"):  # alineadas: trozo y presupuesto múltiplos de 2304, sin adaptativo
            ex = P.SCHED_VARIANTS[name]["extra"]
            self.assertEqual(int(ex[ex.index("--long-prefill-token-threshold") + 1]) % 2304, 0)
            self.assertEqual(int(ex[ex.index("--max-num-batched-tokens") + 1]) % 2304, 0)
            self.assertNotIn("--long-prefill-token-threshold-adaptive", ex)
        # sin extra, igual que antes (paridad con el gateway)
        self.assertEqual(P.build_cmd("k", 32768), P.build_cmd("k", 32768, extra=None))

    def test_choose_variant(self):
        r = {"prod": {"itl_p50_ms_8k": 30, "sibling_p95_s": 0.9, "chat_under_load_p95_s": 10.0, "distinct4_p95_s": 20},
             "fair": {"itl_p50_ms_8k": 31, "sibling_p95_s": 0.9, "chat_under_load_p95_s": 2.0, "distinct4_p95_s": 25},
             "mnbt8k": {"itl_p50_ms_8k": 30, "sibling_p95_s": 0.9, "chat_under_load_p95_s": 2.1, "distinct4_p95_s": 15},
             "junction": {"itl_p50_ms_8k": 30, "sibling_p95_s": 3.0, "chat_under_load_p95_s": 1.0, "distinct4_p95_s": 10}}
        c = P.choose_variant(r)
        self.assertEqual(c["chosen"], "mnbt8k")  # junction no elegible; mnbt8k a <10 % de fair y menor distinct4
        self.assertEqual(P.choose_variant({})["chosen"], None)

    def test_grow_keys_in_measurements(self):
        import json
        doc = json.loads((ROOT / "b3_9_long_context" / "gates.json").read_text(encoding="utf-8"))
        need = [c["lhs"] for c in doc["gates"]["G3-GROW"]["checks"]]
        self.assertEqual(need, ["ttft_p95_s.grow.128k.base", "cached_ratio.grow.128k"])

    def test_warn_lines_and_fp8_variant(self):
        log = ("INFO [launcher.py:199] Route: /v1/completions/render, Methods: POST (disabled)\n"
               "INFO Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled.\n"
               "WARNING Prefix caching is disabled for this model\n")
        self.assertEqual(len(P.warn_lines(log)), 1)
        ex = P.SCHED_VARIANTS["fair-fp8"]["extra"]
        for n in (P.SCHED_VARIANTS["fair-fp8"]["retention"], int(ex[ex.index("--max-num-batched-tokens") + 1]),
                  int(ex[ex.index("--long-prefill-token-threshold") + 1])):
            self.assertEqual(n % 1088, 0)

    def test_per_token_itl(self):
        self.assertEqual([round(x, 6) for x in P.per_token_itl([0.0, 0.03, 0.05], [1, 3, 4])], [15.0, 15.0, 20.0])
        self.assertEqual(len(P.per_token_itl([0.0, 0.03], [None, None])), 1)

    def test_choose_dec(self):
        m = {}
        for arm, itl in (("dec-mtp1", 30.0), ("dec-mtp2", 28.0), ("dec-replay", 39.0)):
            m.update({f"itl_p50_ms.128k.{arm}.base": itl, f"itl_p95_ms.128k.{arm}.base": 50, f"itl_p50_ms.128k.{arm}.lora": 45,
                      f"ttft_p95_s.warm.128k.{arm}.base": 40, f"ttft_p95_s.warm.128k.{arm}.lora": 44,
                      f"top1_agree.{arm}_vs_ctl": 1.0, f"greedy_match.{arm}_vs_ctl": 1.0})
        m["greedy_match.dec-mtp2_vs_ctl"] = 0.8
        self.assertEqual(P.choose_dec(m), {"passed": ["dec-mtp1", "dec-replay"], "chosen": "dec-mtp1"})

    def test_new800_disjoint(self):
        n = P.new800()
        self.assertEqual(len(n), 800)
        self.assertFalse({x["id"] for x in n} & {x["id"] for x in P.short400()})

    def test_acc_measurements_cover_gates(self):
        import json
        items = P.new800()[:6]
        gold = [x["gold"] for x in items]
        lat = {"128k.base": {"ttft_p95_s": 40.0, "itl_p50_ms": 31.0, "itl_p95_ms": 33.0},
               "128k.lora": {"ttft_p95_s": 44.0, "itl_p50_ms": 35.0, "itl_p95_ms": 36.0}}
        load = {"8": {"itl_p50_ms": 30.0, "itl_p95_ms": 60.0, "agg_decode_tok_s": 200.0}}
        res = {"dec-ctl": {"answers": gold, "load": load},
               "fp8-b4352": {"answers": gold, "boot": {"kv_tokens": 573000}, "prefix_80k": {"ttft_hit_p95_s": 0.8}, "latency": lat},
               "dec-mtp2": {"answers": gold, "load": load}}
        m = P.acc_measurements(res, items)
        doc = json.loads((ROOT / "b3_9_long_context" / "gates.json").read_text(encoding="utf-8"))
        need = [c["lhs"] for g in ("G3-FP8-ACC", "G3-MTP-ACC", "G3-MTP-LOAD") for c in doc["gates"][g]["checks"]]
        self.assertEqual([k for k in need if k not in m], [])
        self.assertEqual(m["agg_decode_ratio.c8.mtp2_vs_ctl"], 1.0)

    def test_choose_be(self):
        m = {}
        for arm, hit in (("fp8-triton", 1.2), ("fp8-patch", 0.8)):
            m.update({f"ttft_p95_s.prefix_hit.80k.{arm}.base": hit, f"itl_p50_ms.128k.{arm}.base": 32, f"itl_p95_ms.128k.{arm}.base": 33,
                      f"ttft_p95_s.warm.128k.{arm}.base": 40, f"ttft_p95_s.warm.128k.{arm}.lora": 45, f"kv_tokens.128k.{arm}": 600000,
                      f"top1_agree.{arm}_vs_fp8fi": 1.0, f"mean_abs_dlogprob.{arm}_vs_fp8fi": 0.01})
        self.assertEqual(P.choose_be(m), {"passed": ["fp8-patch"], "chosen": "fp8-patch"})

    def test_short400(self):
        it = P.short400()
        self.assertEqual(len(it), 400)
        self.assertEqual({x["suite"] for x in it}, {"headqa_es", "medmcqa"})
        self.assertEqual([x["id"] for x in it], [x["id"] for x in P.short400()])

    def test_fp8_measurements_cover_gates(self):
        import json
        items = P.short400()[:4]
        par = [{"top1": "A", "top1_logprob": -0.1, "top": {"A": -0.1, "B": -2.0}}]
        lat = {"128k.base": {"ttft_p95_s": 30.0, "itl_p50_ms": 35.0, "itl_p95_ms": 36.0},
               "128k.lora": {"ttft_p95_s": 32.0, "itl_p50_ms": 38.0, "itl_p95_ms": 39.0}}
        top5 = {"base": {"a": 1}, "lora_finanzas_sft": {"b": 1}, "lora_ciencia": {"c": 1}}
        f8 = {"window": 131072, "boot": {"kv_tokens": 500000, "cold_boot_s": 150.0}, "warn_lines": [], "parity": par,
              "lora_top5": top5, "answers": [x["gold"] for x in items], "prefix_32k": {"prefix_hit_ratio": 0.02},
              "prefix_80k": {"ttft_hit_p95_s": 0.7}, "latency": lat}
        bf = {"boot": {"kv_tokens": 300000}, "parity": par, "answers": ["Z"] * 4}
        m = P.fp8_measurements(bf, f8, items)
        doc = json.loads((ROOT / "b3_9_long_context" / "gates.json").read_text(encoding="utf-8"))
        need = [c["lhs"] for g in ("G3-FP8", "G3-128K-FP8") for c in doc["gates"][g]["checks"]]
        self.assertEqual([k for k in need if k not in m], [])
        self.assertEqual(m["acc.short400.fp8"], 100.0)

    def test_prompt_margin_fits_window(self):
        self.assertLessEqual(32768 - P.PROMPT_MARGIN + P.OUT_TOKENS, 32768)


if __name__ == "__main__":
    unittest.main()
