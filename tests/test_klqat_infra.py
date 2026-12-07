"""Tests offline de la adaptacion de infra/scaleway-train/run.ps1 al trabajo `-Job klqat` (KL-QAT N3A-1 de Qwen3.5-2B).

Se ejecuta el run.ps1 REAL con las costuras de prueba (HEAL_TEST_DIR): sin red, sin credenciales, sin recursos. El comportamiento por defecto
(-Job heal) lo cubre tests/test_heal_n1.py y no debe cambiar.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INFRA = ROOT / "infra" / "scaleway-train"


def _powershell():
    return shutil.which("powershell") or shutil.which("pwsh")


@unittest.skipUnless(_powershell(), "sin PowerShell")
class TestKlqatStage(unittest.TestCase):
    def ps(self, command, timeout=120):
        return subprocess.run([_powershell(), "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
                              capture_output=True, text=True, timeout=timeout, cwd=INFRA)

    def make_inputs(self, td: Path):
        model, data = td / "qwen35_2b_n3a1_stage", td / "klqat_2b"
        model.mkdir()
        data.mkdir()
        for f in ("T.gguf", "S_rot.gguf", "tokenizer.json"):
            (model / f).write_bytes(b"x" * 16)
        (model / "parity_report.json").write_text(json.dumps({"pass": True}))
        for f in ("train_ids.npy", "heldout_ids.npy", "ood_ids.npy", "data_manifest.json"):
            (data / f).write_bytes(b"x" * 16)
        (data / "data_verification.json").write_text(json.dumps({"pass": True}))
        return model, data

    def cmd(self, model, data):
        return (f"Remove-Item Env:SCW_SECRET_KEY -ErrorAction SilentlyContinue; "
                f".\\run.ps1 -Job klqat -Stage -DryRun -Tanda klqat2b_t0 -ModelDir '{model}' -DataDir '{data}'")

    def test_run_ps1_parses(self):
        r = self.ps("$e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile('run.ps1',[ref]$null,[ref]$e); $e.Count")
        self.assertEqual(r.stdout.strip(), "0", r.stdout + r.stderr)

    def test_dry_run_ok_then_refuses_each_missing_or_unverified_input(self):
        with tempfile.TemporaryDirectory() as td:
            model, data = self.make_inputs(Path(td))
            r = self.ps(self.cmd(model, data))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("[DryRun] no se ha hecho nada", r.stdout)
            self.assertIn("input/model/qwen35_2b_n3a1_stage/", r.stdout)
            # paridad N3A-1 no verificada -> se niega
            (model / "parity_report.json").write_text(json.dumps({"pass": False}))
            r = self.ps(self.cmd(model, data))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("paridad", (r.stdout + r.stderr).lower())
            (model / "parity_report.json").write_text(json.dumps({"pass": True}))
            # corpus sin verificar -> se niega
            (data / "data_verification.json").write_text(json.dumps({"pass": False}))
            r = self.ps(self.cmd(model, data))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("no esta verificado", r.stdout + r.stderr)
            (data / "data_verification.json").write_text(json.dumps({"pass": True}))
            # falta el alumno rotado -> se niega
            (model / "S_rot.gguf").unlink()
            r = self.ps(self.cmd(model, data))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("S_rot.gguf", r.stdout + r.stderr)

    def test_default_job_is_still_the_qwen4_heal(self):
        with tempfile.TemporaryDirectory() as td:
            r = self.ps(f".\\run.ps1 -Stage -DryRun -Tanda tanda1_heal -ModelDir '{td}' -DataDir '{td}'")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("model.safetensors.index.json", r.stdout + r.stderr)   # sigue exigiendo el checkpoint HF de Qwen4


@unittest.skipUnless(_powershell(), "sin PowerShell")
class TestKlqatDestroy(unittest.TestCase):
    """-Destroy: computo SIEMPRE fuera y verificado; bucket de input/ conservado tras la sonda y tras cualquier fallo/aborto."""
    TANDA = "_test_klqat"
    NAME = "testklqat"
    COMPUTE = ["scaleway_instance_server.train", "scaleway_instance_ip.train", "scaleway_instance_security_group.train", "scaleway_iam_application.train",
               "scaleway_iam_policy.train", "scaleway_iam_api_key.train", "scaleway_object.bundle"]
    STAGE = ["random_id.suffix", "scaleway_account_project.train", "scaleway_object_bucket.train"]

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.tf = INFRA / "tandas" / f"{self.TANDA}.tfvars"
        self.res = INFRA / "results" / self.NAME
        shutil.rmtree(self.res, ignore_errors=True)
        (self.tmp / "state.txt").write_text("\n".join(self.COMPUTE + self.STAGE), encoding="utf-8")
        (self.tmp / "bucket").mkdir()

    def tearDown(self):
        self.tf.unlink(missing_ok=True)
        shutil.rmtree(self.res, ignore_errors=True)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def tfvars(self, keep):
        self.tf.write_text(("# keep_bucket = true\n" if keep else "") + f'tanda = "{self.NAME}"\n', encoding="utf-8")

    def results(self, rule="completed", export="best", write_pack=True, exit_code="0"):
        d = self.res / "klqat"
        d.mkdir(parents=True)
        (self.res / "exit_code.txt").write_text(exit_code)
        (d / "final.json").write_text(json.dumps({"rule": rule, "reason": "test", "export": export}))
        if write_pack:
            (d / f"pack_{export}.safetensors").write_bytes(b"x" * 100)

    def run_destroy(self):
        env = dict(os.environ, HEAL_TEST_DIR=str(self.tmp), FAKE_BUCKET=str(self.tmp / "bucket"), FAKE_AWS_PY=sys.executable,
                   PATH=str(ROOT / "tests" / "fake_aws") + os.pathsep + os.environ["PATH"])
        env.pop("SCW_SECRET_KEY", None)
        r = subprocess.run([_powershell(), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "run.ps1", "-Job", "klqat", "-Destroy", "-Tanda", self.TANDA],
                           capture_output=True, text=True, cwd=INFRA, env=env, timeout=120)
        calls = (self.tmp / "calls.log").read_text().splitlines() if (self.tmp / "calls.log").exists() else []
        tf = [c for c in calls if c.startswith("terraform destroy")]
        return r.returncode, r.stdout + r.stderr, [c for c in tf if "-target=" in c], [c for c in tf if "-target=" not in c]

    def test_probe_tanda_keeps_the_bucket_even_after_a_clean_success(self):
        self.tfvars(keep=True)
        self.results(rule="completed")
        rc, out, targeted, full = self.run_destroy()
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(targeted), 1)
        for a in self.COMPUTE:
            self.assertIn(f"-target={a}", targeted[0])
        for a in self.STAGE:
            self.assertNotIn(f"-target={a}", targeted[0])
        self.assertEqual(full, [])                                   # NO destroy completo: input/ se conserva
        self.assertIn("BUCKET CONSERVADO", out)
        self.assertIn("keep_bucket", out)
        self.assertIn("0 servidores, 0 volumenes, 0 IPs", out)       # verificado por API

    def test_any_abort_or_failure_keeps_the_bucket(self):
        for rule, export, write_pack, ec in (("divergence", "best", False, "0"), ("abort_step100", "best", False, "0"),
                                              ("completed", "best", True, "3"), ("completed", "best", False, "0")):
            shutil.rmtree(self.res, ignore_errors=True)
            self.tfvars(keep=False)
            self.results(rule=rule, export=export, write_pack=write_pack, exit_code=ec)
            (self.tmp / "calls.log").unlink(missing_ok=True)
            rc, out, targeted, full = self.run_destroy()
            self.assertEqual(rc, 0, out)
            self.assertEqual(len(targeted), 1, rule)
            self.assertEqual(full, [], (rule, ec, write_pack))
            self.assertIn("BUCKET CONSERVADO", out)

    def test_verified_success_of_a_non_probe_tanda_follows_the_historic_rule(self):
        self.tfvars(keep=False)
        self.results(rule="completed", export="best")                # pack_best.safetensors descargado y exit_code 0
        rc, out, targeted, full = self.run_destroy()
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(full), 1)                               # sin keep declarado y con exito verificado: destruye tambien el bucket
        self.assertIn("BUCKET + proyecto: SE DESTRUYEN", out)


@unittest.skipUnless(_powershell() and shutil.which("terraform"), "sin PowerShell o terraform")
class TestKlqatTerraform(unittest.TestCase):
    def tf(self, tfvars, expr):
        c = subprocess.run(["terraform", "console", f"-var-file=tandas/{tfvars}.tfvars"], input=expr + "\n", capture_output=True, text=True, cwd=INFRA, timeout=120)
        return float(c.stdout.strip().splitlines()[-1])

    def test_worst_case_cost_fits_the_5_eur_cap_and_both_tandas_share_the_bucket(self):
        subprocess.run(["terraform", "init", "-input=false"], capture_output=True, cwd=INFRA, timeout=300)
        w0, w1 = self.tf("klqat2b_t0", "local.worst_case_eur"), self.tf("klqat2b_t1", "local.worst_case_eur")
        self.assertAlmostEqual(w0, 0.047775 * 32, places=3)
        self.assertAlmostEqual(w1, 0.047775 * 70, places=3)
        self.assertLessEqual(w0 + w1, 5.0)
        t0 = (INFRA / "tandas" / "klqat2b_t0.tfvars").read_text()
        t1 = (INFRA / "tandas" / "klqat2b_t1.tfvars").read_text()
        self.assertIn('tanda                       = "klqat2b"', t0)
        self.assertIn('tanda                       = "klqat2b"', t1)    # mismo bucket: un solo -Stage
        self.assertIn("# keep_bucket = true", t0)
        self.assertIn("PLACEHOLDER", t1)                                # t1 no se lanza sin calibrar con el tok/s de t0


class TestKlqatBundle(unittest.TestCase):
    def test_bundle_is_consistent_and_has_no_leaks(self):
        r = subprocess.run([sys.executable, str(INFRA / "make_bundle_klqat.py"), "--check"], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        run_sh = (INFRA / "klqat" / "run_klqat.sh").read_text()
        self.assertIn("USE_HUB_KERNELS=NO", run_sh)
        self.assertIn("--require-fla", run_sh)
        code = "\n".join(l for l in run_sh.splitlines() if not l.lstrip().startswith("#"))
        self.assertNotIn("--resume-from", code)                         # la Tanda 1 es de una sola pieza (solo se menciona en comentarios)
        self.assertIn('rm -f "$OUT/resume.pt"', run_sh)
        self.assertNotIn(b"\r\n".decode(), run_sh)                      # LF


if __name__ == "__main__":
    unittest.main()
