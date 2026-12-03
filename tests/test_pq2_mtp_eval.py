"""Tests unitarios offline (sin GPU) para b3_4_pq2_mtp_ncols24."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from b3_4_pq2_mtp_ncols24 import eval_heldout_mtp, eval_sealed_mtp, mtp_common


class TestGpuExclusivityAndThermalGuards(unittest.TestCase):
    def test_blocks_immediately_when_nvidia_smi_reports_active_pid(self) -> None:
        with mock.patch("subprocess.check_output", return_value="12345\n"):
            ok, procs = mtp_common.check_gpu_exclusive()
        self.assertFalse(ok)
        self.assertEqual(len(procs), 1)
        self.assertEqual(procs[0]["pid"], "12345")

    def test_blocks_cuda_process_with_vram_while_allowing_wddm_gui(self) -> None:
        wddm_only = (
            "1664, [Insufficient Permissions], [N/A]\n"
            "9428, C:\\Program Files\\Docker\\Docker\\frontend\\Docker Desktop.exe, [N/A]\n"
            "10588, C:\\Windows\\SystemApps\\StartMenuExperienceHost.exe, [N/A]\n"
            "9176, C:\\Users\\juanp\\AppData\\Local\\Programs\\antigravity\\Antigravity.exe, [N/A]\n"
        )
        self.assertEqual(mtp_common.parse_active_gpu_processes(wddm_only), [])

        busy_csv = wddm_only + "44321, /usr/local/bin/llama-server, 1897 MiB\n"
        active = mtp_common.parse_active_gpu_processes(busy_csv)
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["pid"], "44321")

    def test_eval_sealed_mtp_aborts_when_gpu_busy(self) -> None:
        buf = io.StringIO()
        with (
            mock.patch.object(eval_sealed_mtp, "check_gpu_exclusive", return_value=(False, [{"pid": "999"}])),
            mock.patch.object(eval_sealed_mtp, "query_gpu_temp_c", return_value=52),
            mock.patch.object(sys, "argv", ["eval_sealed_mtp.py", "--target-file", "b3_4_pq2_mtp_ncols24/pq2_0_mtp_pascal.cuh"]),
            contextlib.redirect_stdout(buf),
        ):
            rc = eval_sealed_mtp.main()
        self.assertEqual(rc, 1)
        payload = json.loads(buf.getvalue().strip().splitlines()[-1])
        self.assertFalse(payload["quality_gate"])
        self.assertTrue(payload["higher_is_better"])
        self.assertIn("GPU ocupada", payload["details"]["reason"])


class TestPtxasShaAndQualityGates(unittest.TestCase):
    def test_parse_ptxas_regs_and_spills(self) -> None:
        log = """
ptxas info    : Compiling entry function '_Z21mul_mat_vec_pq2_0_mtpILi2EEvPKvS1_Pfiiiii' for 'sm_61'
ptxas info    : Function properties for _Z21mul_mat_vec_pq2_0_mtpILi2EEvPKvS1_Pfiiiii
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 44 registers, used 0 barriers, 368 bytes cmem[0]
ptxas info    : Compiling entry function '_Z21mul_mat_vec_pq2_0_mtpILi4EEvPKvS1_Pfiiiii' for 'sm_61'
ptxas info    : Function properties for _Z21mul_mat_vec_pq2_0_mtpILi4EEvPKvS1_Pfiiiii
    32 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 68 registers, used 0 barriers, 368 bytes cmem[0]
ptxas info    : Compiling entry function '_Z21mul_mat_vec_pq2_0_mtpILi8EEvPKvS1_Pfiiiii' for 'sm_61'
ptxas info    : Used 168 registers, used 0 barriers, 368 bytes cmem[0]
ptxas info    : Compiling entry function '_Z16unrelated_kernelv' for 'sm_61'
ptxas info    : Used 96 registers, used 0 barriers, 320 bytes cmem[0]
"""
        stats = mtp_common.parse_ptxas_stats(log, kernel_filter="mul_mat_vec_pq2_0_mtp")
        self.assertEqual(stats["ptxas_regs"], 68)
        self.assertEqual(stats["ptxas_spills"], 40)
        self.assertEqual(stats["regs_by_ncols"], {"c2": 44, "c4": 68})
        self.assertNotIn("_Z16unrelated_kernelv", stats["per_kernel"])

    def test_resolve_libggml_cuda_path_prefers_versioned_regular_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            real = d / "libggml-cuda.so.0.27.0"
            real.write_bytes(b"elf")
            found = mtp_common.resolve_libggml_cuda_path(d)
            self.assertEqual(found, real)

    def test_compute_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "libggml-cuda.so"
            p.write_bytes(b"sm61-pq2-mtp-test")
            digest = mtp_common.compute_sha256(p)
        self.assertEqual(len(digest), 64)
        self.assertTrue(all(ch in "0123456789abcdef" for ch in digest))

    def test_quality_gate_rejects_regressions(self) -> None:
        base_ok = dict(
            tg128=49.25,
            pp512=301.09,
            mtp_accept_pct=70.5,
            kld_ub3=0.0,
            same_top_ub3=100.0,
            harness_ok=True,
            error_detected=False,
        )
        self.assertTrue(mtp_common.compute_mtp_quality_gate(**base_ok))

        for bad_kwargs in (
            {"tg128": 47.99},
            {"pp512": 294.9},
            {"mtp_accept_pct": 67.9},
            {"kld_ub3": 5.1e-4},
            {"same_top_ub3": 98.9},
            {"harness_ok": False},
            {"error_detected": True},
        ):
            kw = dict(base_ok)
            kw.update(bad_kwargs)
            self.assertFalse(mtp_common.compute_mtp_quality_gate(**kw), msg=f"Should fail for {bad_kwargs}")

    def test_eval_sealed_mtp_full_json_schema_with_mocks(self) -> None:
        fake_build = {
            "returncode": 0,
            "build_dir": Path("b3_4_pq2_mtp_ncols24/.build_mtp"),
            "bin_dir": Path("b3_4_pq2_mtp_ncols24/.build_mtp/bin"),
            "binary_sha256": "a" * 64,
            "ptxas_regs": 46,
            "ptxas_spills": 0,
            "harness": {
                "quality_gate": True,
                "microbench_ncols2_gflops": 810.5,
                "microbench_ncols3_gflops": 1020.25,
                "microbench_ncols4_gflops": 1150.75,
            },
            "log_tail": "",
        }
        bench_stdout = (
            "BENCH_START\n"
            + json.dumps([{"n_prompt": 512, "n_gen": 0, "avg_ts": 301.2}, {"n_prompt": 0, "n_gen": 128, "avg_ts": 49.4}])
            + "\nBENCH_END\nMean KLD: 0.000010\nSame top p: 99.800%\n"
        )
        srv_stdout = 'MTP_RESULT:{"mtp_decode_tps": 61.4, "mtp_prefill_tps": 248.0, "mtp_accept_pct": 70.8}\n'

        mock_g = mock.MagicMock(returncode=0, stdout=bench_stdout, stderr="")
        mock_s = mock.MagicMock(returncode=0, stdout=srv_stdout, stderr="")

        buf = io.StringIO()
        with (
            mock.patch.object(eval_sealed_mtp, "check_gpu_exclusive", return_value=(True, [])),
            mock.patch.object(eval_sealed_mtp, "wait_for_gpu_temp", return_value=58),
            mock.patch.object(eval_sealed_mtp, "query_gpu_temp_c", return_value=64),
            mock.patch.object(eval_sealed_mtp, "rebuild_mtp_binaries", return_value=fake_build),
            mock.patch.object(eval_sealed_mtp, "run_docker_cmd", side_effect=[mock_g, mock_s]),
            mock.patch.object(Path, "is_file", return_value=True),
            mock.patch.object(sys, "argv", ["eval_sealed_mtp.py", "--target-file", "b3_4_pq2_mtp_ncols24/pq2_0_mtp_pascal.cuh"]),
            contextlib.redirect_stdout(buf),
        ):
            rc = eval_sealed_mtp.main()

        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue().strip().splitlines()[-1])
        self.assertEqual(payload["metric"], 61.4)
        self.assertTrue(payload["higher_is_better"])
        self.assertTrue(payload["quality_gate"])
        self.assertEqual(payload["binary_sha256"], "a" * 64)
        self.assertEqual(payload["gpu_temp_c"], 64)
        for key in (
            "mtp_decode_tps",
            "mtp_prefill_tps",
            "mtp_accept_pct",
            "tg128",
            "pp512",
            "kld_ub3",
            "same_top_ub3",
            "microbench_ncols2_gflops",
            "microbench_ncols3_gflops",
            "microbench_ncols4_gflops",
            "ptxas_regs",
            "ptxas_spills",
        ):
            self.assertIn(key, payload["details"])

    def test_heldout_ub_kld_validator(self) -> None:
        good = {f"ub{u}": {"mean_kld": 1e-5, "same_top_pct": 99.6} for u in (1, 2, 3, 4, 512)}
        self.assertTrue(eval_heldout_mtp.evaluate_heldout_ub_kld(good))

        bad_kld = dict(good)
        bad_kld["ub4"] = {"mean_kld": 6e-4, "same_top_pct": 99.8}
        self.assertFalse(eval_heldout_mtp.evaluate_heldout_ub_kld(bad_kld))

        bad_top = dict(good)
        bad_top["ub2"] = {"mean_kld": 1e-5, "same_top_pct": 98.5}
        self.assertFalse(eval_heldout_mtp.evaluate_heldout_ub_kld(bad_top))

        self.assertFalse(eval_heldout_mtp.check_text_coherence("loop " * 15)[0])
        self.assertTrue(eval_heldout_mtp.check_text_coherence("Pascal GP107 has 5 SMs and uses __dp4a efficiently.")[0])

    def test_has_cuda_or_numeric_error_tolerates_chunk1_zero_diff_std_nan(self) -> None:
        chunk1_exact = (
            "   1      10.7256 ±    2.2424      -0.00000 ±       -nan      "
            "-0.00000 ±    0.00000     0.001 ±  0.000 %    100.000 ±  0.000 %\n"
        )
        self.assertFalse(mtp_common.has_cuda_or_numeric_error(chunk1_exact))
        self.assertTrue(mtp_common.has_cuda_or_numeric_error("Mean KLD: nan"))
        self.assertTrue(mtp_common.has_cuda_or_numeric_error("CUDA error: an illegal memory access"))


if __name__ == "__main__":
    unittest.main()
