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

    def test_prompt_margin_fits_window(self):
        self.assertLessEqual(32768 - P.PROMPT_MARGIN + P.OUT_TOKENS, 32768)


if __name__ == "__main__":
    unittest.main()
