"""Tests del kit cloud de B2.2 (sin GPU). Los JSON de ejemplo son SINTÉTICOS: solo ejercitan el código."""
import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "observability"))
import make_dashboard  # noqa: E402
import run_load_suite as S  # noqa: E402


def args(**kw):
    base = dict(base_url="http://localhost:8000", model="m", input_len=1024, output_len=256, prefix_len=512,
                prompts_per_slot=8, min_prompts=32, out=Path("out"), concurrency=S.LEVELS)
    base.update(kw)
    return argparse.Namespace(**base)


class TestSuite(unittest.TestCase):
    def test_comando_bench(self):
        a = args()
        u, s = S.bench_cmd(a, "unique", 16), S.bench_cmd(a, "shared", 16)
        val = lambda cmd, flag: cmd[cmd.index(flag) + 1]  # noqa: E731
        self.assertEqual(u[:3], ["vllm", "bench", "serve"])
        self.assertEqual((val(u, "--random-prefix-len"), val(u, "--random-input-len")), ("0", "1024"))
        self.assertEqual((val(s, "--random-prefix-len"), val(s, "--random-input-len")), ("512", "512"))
        self.assertEqual(val(u, "--max-concurrency"), "16")
        self.assertEqual(val(u, "--num-prompts"), "128")
        self.assertEqual(val(S.bench_cmd(a, "unique", 1), "--num-prompts"), "32")
        seeds = {val(S.bench_cmd(a, m, c), "--seed") for m in ("unique", "shared") for c in S.LEVELS}
        self.assertEqual(len(seeds), 10, "cada punto de la matriz debe usar una semilla distinta")

    def test_extract_claves_de_vllm_bench(self):
        res = {"completed": 64, "duration": 12.5, "request_throughput": 5.1, "output_throughput": 1300.0,
               "median_ttft_ms": 80.0, "p95_ttft_ms": 140.0, "p99_ttft_ms": 190.0, "mean_ttft_ms": 90.0,
               "median_tpot_ms": 14.0, "p99_tpot_ms": 22.0, "p99_itl_ms": 30.0, "p99_e2el_ms": 4000.0, "extra": "x"}
        row = S.extract(res)
        self.assertEqual(row["ttft_p50_ms"], 80.0)
        self.assertEqual(row["ttft_p99_ms"], 190.0)
        self.assertEqual(row["tpot_p50_ms"], 14.0)
        self.assertEqual(row["e2el_p99_ms"], 4000.0)
        self.assertEqual(row["output_throughput"], 1300.0)

    def test_informe_sintetico_marcado(self):
        with tempfile.TemporaryDirectory() as d:
            S.write_report(Path(d), S.synthetic_runs(), S.config(args()), synthetic=True)
            md = (Path(d) / "report.md").read_text(encoding="utf-8")
            self.assertIn("SINTÉTICO", md)
            self.assertTrue(json.loads((Path(d) / "runs.json").read_text())["synthetic"])
            self.assertIn("Prefijo compartido", md)

    def test_dashboard(self):
        dash = make_dashboard.build()
        exprs = " ".join(t["expr"] for p in dash["panels"] for t in p["targets"])
        for metric in ("vllm:time_to_first_token_seconds_bucket", "vllm:request_time_per_output_token_seconds_bucket",
                       "vllm:inter_token_latency_seconds_bucket", "vllm:kv_cache_usage_perc", "vllm:num_requests_running",
                       "vllm:num_requests_waiting", "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total",
                       "DCGM_FI_DEV_GPU_UTIL_RATIO"):
            self.assertIn(metric, exprs)
        self.assertEqual(len({p["id"] for p in dash["panels"]}), len(dash["panels"]))
        saved = json.loads((HERE.parent / "observability" / "grafana" / "dashboards" / "vllm-serving.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, dash, "el JSON versionado no coincide con make_dashboard.py: regenéralo")


if __name__ == "__main__":
    unittest.main()
