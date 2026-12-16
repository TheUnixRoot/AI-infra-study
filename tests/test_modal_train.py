"""Tests offline de infra/modal-train (presupuesto, jobs, preflight). No importan `modal` ni lanzan nada."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MT = REPO / "infra" / "modal-train"
if str(MT) not in sys.path:
    sys.path.insert(0, str(MT))

import modal_budget as B  # noqa: E402


class TestJobs(unittest.TestCase):
    def test_all_jobs_well_formed(self):
        names = sorted(p.stem for p in (MT / "jobs").glob("*.json"))
        self.assertIn("m0_smoke", names)
        for n in names:
            j = B.load_job(n)
            self.assertEqual(j["name"], n)
            self.assertIn(j["gpu"], B.RATE_USD_H)
            self.assertLessEqual(B.worst_case_usd(j), j["max_usd"], n)

    def test_only_ready_jobs_validate(self):
        self.assertEqual(B.validate_job(B.load_job("m0_smoke")), [])
        self.assertTrue(any("template" in e for e in B.validate_job(B.load_job("heal_1c"))))

    def test_training_job_needs_gate0_and_resume(self):
        j = dict(B.load_job("m0_smoke"), trains=True)
        errs = B.validate_job(j)
        self.assertTrue(any("gate0_local" in e for e in errs) and any("resume_test_local" in e for e in errs))

    def test_0plus_is_h200_bf16(self):
        j = B.load_job("lora35_0plus")
        self.assertEqual(j["gpu"], "H200")
        self.assertIn("BF16", j["purpose"])


class TestBudget(unittest.TestCase):
    def test_worst_case(self):
        self.assertEqual(B.worst_case_usd({"gpu": "H100", "max_minutes": 60}), 4.29)

    def test_monthly_credit(self):
        with tempfile.TemporaryDirectory() as d:
            led = Path(d) / "ledger.jsonl"
            job = {"gpu": "H200", "max_minutes": 120}                      # 9,98 $
            self.assertEqual(B.credit_check(job, "2027-01", led), [])
            for _ in range(3):
                B.ledger_append({"month": "2027-01", "worst_case_usd": 7.5}, led)
            self.assertTrue(B.credit_check(job, "2027-01", led))          # 22,5 + 9,98 > 30
            B.ledger_append({"month": "2027-01", "worst_case_usd": 10.0, "actual_usd": 1.0}, led)
            self.assertAlmostEqual(B.committed_usd("2027-01", led), 23.5)  # cuenta el gasto real, no el peor caso
            self.assertEqual(B.credit_check(job, "2027-02", led), [])      # el crédito es mensual


class TestPreflight(unittest.TestCase):
    def test_bundle_sha_and_match(self):
        sha = B.bundle_sha()
        self.assertEqual(sha, B.bundle_sha())
        job = B.load_job("m0_smoke")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ok.json"
            self.assertTrue(B.preflight_matches(job, p))
            p.write_text(json.dumps({"job": "m0_smoke", "bundle_sha": sha}))
            self.assertEqual(B.preflight_matches(job, p), [])
            p.write_text(json.dumps({"job": "heal_1c", "bundle_sha": "x"}))
            self.assertEqual(len(B.preflight_matches(job, p)), 2)


if __name__ == "__main__":
    unittest.main()


class TestContainerImport(unittest.TestCase):
    """Incidente M0 (2026-12-16): en el contenedor modal_app.py vive en /root/ y no hay repo detrás."""

    def test_imports_outside_repo(self):
        try:
            import modal  # noqa: F401
        except ImportError:
            self.skipTest("modal no instalado")
        import shutil
        import subprocess
        src = Path(__file__).resolve().parents[1] / "infra" / "modal-train" / "modal_app.py"
        with tempfile.TemporaryDirectory() as t:
            shutil.copy(src, Path(t) / "modal_app.py")
            r = subprocess.run([sys.executable, "-c", "import modal_app"], cwd=t, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])


class TestS0Probe(unittest.TestCase):
    def test_selftest(self):
        try:
            import safetensors  # noqa: F401
        except ImportError:
            self.skipTest("safetensors no instalado")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infra" / "modal-train"))
        import s0_probe
        self.assertEqual(s0_probe.selftest(), 0)


class TestVerifyServed(unittest.TestCase):
    def test_selftest(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infra" / "modal-train"))
        import verify_served
        self.assertEqual(verify_served.selftest(), 0)
