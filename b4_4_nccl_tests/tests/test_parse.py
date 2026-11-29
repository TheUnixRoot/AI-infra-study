"""Tests del parser con logs SINTÉTICOS de formato (las cifras no son mediciones: solo ejercitan el parser)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import parse_nccl_results as P  # noqa: E402


def fake_log(test="all_reduce", nranks=4, algbws=(0.0, 1.0, 10.0, 100.0), extra_noise=True, wrong="0"):
    """Construye una salida con la misma estructura que nccl-tests: líneas '# Rank', cabecera, unidades, filas y media."""
    f = P.FACTORS[test](nranks)
    out = ["# nccl-tests (log SINTÉTICO para tests del parser; cifras no medidas)",
           "#  Using devices"]
    out += [f"#  Rank {r:2d} Group  0 Pid  100{r} on   testhost device {r:2d} [0x{r:02x}] Fake GPU" for r in range(nranks)]
    out += ["#",
            "#                                                              out-of-place                       in-place          ",
            "#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong",
            "#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)       "]
    size = 8
    for a in algbws:
        b = round(a * f, 2)
        out.append(f"{size:12d} {size // 4:13d}     float     sum      -1    12.34 {a:7.2f} {b:7.2f} {wrong:>6s}    12.30 {a:7.2f} {b:7.2f} {wrong:>6s}")
        if extra_noise:
            out.append("testhost:1234:1234 [0] NCCL INFO some log line interleaved with the table")
        size *= 1024
    out += ["# Out of bounds values : 0 OK", "# Avg bus bandwidth    : 27.75 ", "#",
            "testhost:1234:1234 [0] NCCL INFO NCCL version 2.27.7+cuda12.9"]
    return "\n".join(out) + "\n"


class TestParse(unittest.TestCase):
    def test_tabla_basica(self):
        p = P.parse_log(fake_log(), test="all_reduce")
        self.assertEqual(p["nranks"], 4)
        self.assertEqual(len(p["rows"]), 8)  # 4 tamaños × (out-of-place, in-place)
        self.assertEqual({r["mode"] for r in p["rows"]}, {"out-of-place", "in-place"})
        self.assertEqual(p["rows"][0]["size_bytes"], 8)
        self.assertAlmostEqual(p["rows"][-1]["busbw_gbps"], 150.0)  # 100 × 2(4-1)/4
        self.assertEqual(p["avg_busbw_gbps"], 27.75)
        self.assertEqual(p["nccl_version"], "2.27.7+cuda12.9")

    def test_ignora_lineas_de_log_intercaladas(self):
        self.assertEqual(len(P.parse_log(fake_log(extra_noise=True), test="all_reduce")["rows"]), 8)

    def test_factor_por_colectiva(self):
        for test in ("all_reduce", "all_gather", "alltoall", "reduce_scatter"):
            p = P.parse_log(fake_log(test=test, nranks=8), test=test)
            self.assertEqual(P.check_factor(p), [], test)
        p = P.parse_log(fake_log(test="all_gather", nranks=8), test="all_reduce")  # factor equivocado
        self.assertTrue(P.check_factor(p))

    def test_wrong_na_y_sin_cabecera(self):
        p = P.parse_log(fake_log(wrong="N/A"), test="all_reduce")
        self.assertEqual(p["rows"][0]["wrong"], "N/A")
        with self.assertRaises(P.ParseError):
            P.parse_log("no es una salida de nccl-tests\n")

    def test_cli_genera_informe(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "all_reduce_perf_p2p1.log").write_text(fake_log(algbws=(1.0, 50.0, 200.0, 300.0)), encoding="utf-8")
            (d / "all_reduce_perf_p2p0.log").write_text(fake_log(algbws=(1.0, 10.0, 15.0, 20.0)), encoding="utf-8")
            r = subprocess.run([sys.executable, str(HERE.parent / "parse_nccl_results.py"), *map(str, sorted(d.glob("*.log"))),
                                "--out", str(d / "out")], capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(r.returncode, 0, r.stderr)
            summary = json.loads((d / "out" / "nccl_results.json").read_text(encoding="utf-8"))["summary"]
            self.assertAlmostEqual(summary["all_reduce|p2p=1"]["max_busbw_gbps"], 450.0)
            self.assertAlmostEqual(summary["all_reduce|p2p=0"]["max_busbw_gbps"], 30.0)
            report = (d / "out" / "nccl_report.md").read_text(encoding="utf-8")
            self.assertIn("× 15.00 con P2P", report)
            self.assertIn("✅ coherente", report)


if __name__ == "__main__":
    unittest.main()
