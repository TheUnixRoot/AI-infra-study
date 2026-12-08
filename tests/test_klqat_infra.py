"""Tests offline de la adaptacion de infra/scaleway-train/run.ps1 al trabajo `-Job klqat` (KL-QAT N3A-1 de Qwen3.5-2B).

Se ejecuta el run.ps1 REAL con las costuras de prueba (HEAL_TEST_DIR): sin red, sin credenciales, sin recursos. El comportamiento por defecto
(-Job heal) lo cubre tests/test_heal_n1.py y no debe cambiar.
"""
import json
import math
import os
import re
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
                              capture_output=True, text=True, errors="replace", timeout=timeout, cwd=INFRA)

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
                           capture_output=True, text=True, errors="replace", cwd=INFRA, env=env, timeout=120)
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
        c = subprocess.run(["terraform", "console", f"-var-file=tandas/{tfvars}.tfvars"], input=expr + "\n", capture_output=True, text=True, errors="replace", cwd=INFRA, timeout=120)
        return float(c.stdout.strip().splitlines()[-1])

    def test_worst_case_cost_and_both_tandas_share_the_bucket(self):
        subprocess.run(["terraform", "init", "-input=false"], capture_output=True, cwd=INFRA, timeout=300)
        w0, w1 = self.tf("klqat2b_t0", "local.worst_case_eur"), self.tf("klqat2b_t1", "local.worst_case_eur")
        self.assertAlmostEqual(w0, 0.047775 * 32, places=3)
        self.assertLessEqual(w0, 1.6)
        self.assertLessEqual(w1, 7.2)                                    # Fase 1: ~4-7 EUR de H100 (peor caso con facturacion por minuto)
        t0 = (INFRA / "tandas" / "klqat2b_t0.tfvars").read_text()
        t1 = (INFRA / "tandas" / "klqat2b_t1.tfvars").read_text()
        self.assertIn('tanda                       = "klqat2b"', t0)
        self.assertIn('tanda                       = "klqat2b"', t1)    # mismo bucket: un solo -Stage
        self.assertIn("# keep_bucket = true", t0)
        self.assertIn("# keep_bucket = true", t1)
        self.assertIn("CALIBRADA", t1)                                  # T1 calibrada con el tok/s medido en T0 (calibrate_klqat_t1.py)
        self.assertIn("--gate-seconds 240", t1)                         # el gate del minuto 2 tardo 108 s con limite de 120 s en T0: margen insuficiente


class TestKlqatBundle(unittest.TestCase):
    def test_bundle_is_consistent_and_has_no_leaks(self):
        r = subprocess.run([sys.executable, str(INFRA / "make_bundle_klqat.py"), "--check"], capture_output=True, text=True, errors="replace", timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        run_sh = (INFRA / "klqat" / "run_klqat.sh").read_text()
        self.assertIn("USE_HUB_KERNELS=NO", run_sh)
        self.assertIn("--require-fla", run_sh)
        code = "\n".join(l for l in run_sh.splitlines() if not l.lstrip().startswith("#"))
        # --resume-from solo existe como opcion EXPLICITA (USE_RESUME=1): por defecto la corrida es de una sola pieza
        self.assertEqual(code.count("--resume-from"), 1)
        i = code.index("--resume-from")
        self.assertIn('if [ "${USE_RESUME:-0}" = "1" ]; then', code[:i])
        self.assertIn("fi", code[i:])
        self.assertIn('rm -f "$OUT/resume.pt"', run_sh)
        self.assertNotIn(b"\r\n".decode(), run_sh)                      # LF


@unittest.skipUnless(_powershell(), "sin PowerShell")
class TestPreflightGuard(unittest.TestCase):
    """`run.ps1 -Job klqat -Up` se niega sin un preflight gratuito en verde para ESTE bundle (incidentes del 2026-12-07)."""
    PF = INFRA / "preflight_ok.json"

    def setUp(self):
        self.backup = self.PF.read_bytes() if self.PF.exists() else None
        self.PF.unlink(missing_ok=True)

    def tearDown(self):
        self.PF.unlink(missing_ok=True)
        if self.backup is not None:
            self.PF.write_bytes(self.backup)

    def up(self):
        env = dict(os.environ, HEAL_TEST_DIR=tempfile.gettempdir())      # costura de prueba: sin credenciales; el guard salta ANTES de terraform
        env.pop("SCW_SECRET_KEY", None)
        r = subprocess.run([_powershell(), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "run.ps1", "-Job", "klqat", "-Up", "-Tanda", "klqat2b_t0"],
                           capture_output=True, text=True, errors="replace", cwd=INFRA, env=env, timeout=120)
        return r.returncode, r.stdout + r.stderr

    def test_refuses_without_preflight(self):
        rc, out = self.up()
        self.assertNotEqual(rc, 0)
        self.assertIn("Falta preflight_ok.json", out)

    def test_refuses_when_the_bundle_changed_after_the_preflight(self):
        self.PF.write_text(json.dumps({"tanda": "klqat2b_t0", "bundle_manifest_sha256": "0" * 64}), encoding="utf-8")
        rc, out = self.up()
        self.assertNotEqual(rc, 0)
        self.assertIn("El bundle cambio despues del preflight", out)

    def test_refuses_a_preflight_of_another_tanda(self):
        self.PF.write_text(json.dumps({"tanda": "otra", "bundle_manifest_sha256": "0" * 64}), encoding="utf-8")
        rc, out = self.up()
        self.assertNotEqual(rc, 0)
        self.assertIn("es de la tanda 'otra'", out)


class TestKlqatT1Calibration(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(INFRA))
        import calibrate_klqat_t1 as C
        self.C = C

    def test_plan_arithmetic(self):
        p = self.C.plan(427, 4000.0, 12.0, 25.0, 70.0, 0.15)
        self.assertEqual(p["steps"], 427)
        self.assertAlmostEqual(p["step_s"], 65536 / 4000, places=2)
        # 427 pasos x 16.384 s + 17 evals ligeras x 25 s + 4 completas x 70 s = 7 003 s + 705 s -> 128.5 min
        self.assertAlmostEqual(p["train_min"], (427 * 16.384 + 17 * 25 + 4 * 70) / 60, delta=0.1)
        self.assertEqual(p["window_min"], __import__("math").ceil(p["train_min"] * 1.15))
        self.assertEqual(p["max_minutes"], p["window_min"] + 12 + 8)
        self.assertAlmostEqual(p["worst_case_eur"], round(0.047775 * (p["max_minutes"] + 10), 2), places=2)
        self.assertLess(p["expected_eur"], p["worst_case_eur"])

    def test_faster_throughput_is_cheaper_and_full_cycle_fits_the_6_eur_goal_at_8k(self):
        slow, fast = self.C.plan(427, 4000.0, 12.0, 25.0, 70.0, 0.15), self.C.plan(427, 8000.0, 12.0, 25.0, 70.0, 0.15)
        self.assertLess(fast["expected_eur"], slow["expected_eur"])
        self.assertLessEqual(fast["expected_eur"], 6.0)

    def test_reads_t0_results(self):
        with tempfile.TemporaryDirectory() as td:
            k = Path(td) / "klqat"
            k.mkdir()
            (k / "gate_minute2.json").write_text(json.dumps({"tok_s": 3000.0, "peak_vram_gib": 41.5}))
            (k / "train_log.jsonl").write_text("\n".join(json.dumps({"step": i, "tok_s": v}) for i, v in enumerate([1000, 4000, 4200, 4100], 1)))
            (Path(td) / "timings.jsonl").write_text(json.dumps({"step": "inputs_downloaded", "uptime_s": 360}))
            m = self.C.from_t0(Path(td))
            self.assertEqual(m["tok_s_train"], 4100)                 # mediana sin el 1er paso (calentamiento)
            self.assertEqual(m["peak_vram_gib"], 41.5)
            self.assertEqual(m["boot_min_to_inputs"], 6.0)


@unittest.skipUnless(_powershell(), "sin PowerShell")
class TestKlqatTrainingState(unittest.TestCase):
    """Un estado de entrenamiento guardado en el bucket (state_*.ptstate) no se pierde por accidente: -ClearOut y -PurgeBucket se niegan; -PromoteState lo copia a input/resume/."""
    TANDA, NAME = "_test_state", "teststate"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.tf = INFRA / "tandas" / f"{self.TANDA}.tfvars"
        self.tf.write_text(f'tanda = "{self.NAME}"\n', encoding="utf-8")
        self.res = INFRA / "results" / self.NAME
        shutil.rmtree(self.res, ignore_errors=True)
        (self.res / "klqat").mkdir(parents=True)
        (self.res / "klqat" / "final.json").write_text(json.dumps({"rule": "completed", "export": "last"}))   # resultados ya descargados
        self.out = self.tmp / "bucket" / "out" / self.NAME / "klqat"
        self.out.mkdir(parents=True)
        (self.out / "state_lite_step120.ptstate").write_bytes(b"a" * 50)
        (self.out / "state_lite_step427.ptstate").write_bytes(b"b" * 100)
        (self.out / "final.json").write_text("{}")
        (self.tmp / "state.txt").write_text("random_id.suffix\nscaleway_account_project.train\nscaleway_object_bucket.train", encoding="utf-8")

    def tearDown(self):
        self.tf.unlink(missing_ok=True)
        shutil.rmtree(self.res, ignore_errors=True)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def ps(self, *flags):
        env = dict(os.environ, HEAL_TEST_DIR=str(self.tmp), FAKE_BUCKET=str(self.tmp / "bucket"), FAKE_AWS_PY=sys.executable,
                   PATH=str(ROOT / "tests" / "fake_aws") + os.pathsep + os.environ["PATH"])
        env.pop("SCW_SECRET_KEY", None)
        r = subprocess.run([_powershell(), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "run.ps1", "-Job", "klqat", *flags, "-Tanda", self.TANDA],
                           capture_output=True, text=True, errors="replace", cwd=INFRA, env=env, timeout=120)
        return r.returncode, r.stdout + r.stderr

    def test_clearout_and_purge_refuse_while_the_state_is_not_promoted(self):
        rc, out = self.ps("-ClearOut")
        self.assertNotEqual(rc, 0)
        self.assertIn("NO esta promovido", out)
        self.assertTrue((self.out / "state_lite_step427.ptstate").exists())              # nada se borro
        rc, out = self.ps("-Destroy", "-PurgeBucket", "-Yes")
        self.assertNotEqual(rc, 0)
        self.assertIn("guarda un estado de entrenamiento", out)

    def test_promote_copies_the_latest_step_inside_the_bucket_and_then_clearout_is_allowed(self):
        rc, out = self.ps("-PromoteState")
        self.assertEqual(rc, 0, out)
        self.assertIn("state_lite_step427.ptstate", out)                                  # el de mayor paso, no el de menor
        promoted = self.tmp / "bucket" / "input" / "resume" / "resume.pt"
        self.assertEqual(promoted.read_bytes(), b"b" * 100)
        rc, out = self.ps("-ClearOut")
        self.assertEqual(rc, 0, out)
        self.assertFalse((self.out / "state_lite_step427.ptstate").exists())              # out/ vaciado
        self.assertTrue(promoted.exists())                                                # el estado sigue en input/resume/

    def test_promote_without_a_state_says_so(self):
        for f in self.out.glob("state_*"):
            f.unlink()
        rc, out = self.ps("-PromoteState")
        self.assertNotEqual(rc, 0)
        self.assertIn("No hay ningun state_*.ptstate", out)


class TestStopPolicyPreflight(unittest.TestCase):
    """Leccion de la Tanda 1 (paro en el paso 300/427 por `success`): el preflight exige una politica de parada EXPLICITA en toda corrida PHASE=train."""

    def setUp(self):
        sys.path.insert(0, str(INFRA))
        import preflight_paid_run as P
        self.P = P

    def test_tanda1_without_explicit_policy_is_rejected(self):
        with self.assertRaises(SystemExit) as cm:
            self.P.stop_policy("klqat2b_t1", [])
        self.assertIn("success-kl-ratio", str(cm.exception))

    def test_tanda2_with_explicit_policy_passes_and_the_probe_does_not_apply(self):
        steps = []
        self.P.stop_policy("klqat2b_t2", steps)
        self.P.stop_policy("klqat2b_t0", steps)                         # PHASE=gate: no aplica
        self.assertTrue(all(s["ok"] for s in steps))
        t2 = (INFRA / "tandas" / "klqat2b_t2.tfvars").read_text()
        self.assertIn("--success-kl-ratio 0", t2)
        self.assertIn("--abort-step 1000000", t2)
        self.assertIn("STEPS=427", t2)
        self.assertIn("KEEP_LATENT=1", t2)

    def test_runner_saves_the_state_by_default_and_fetch_does_not_download_it(self):
        sh = (INFRA / "klqat" / "run_klqat.sh").read_text()
        self.assertIn("KEEP_STATE:-full", sh)                               # por defecto se guarda el estado FULL (con Adam)
        self.assertIn('state_${STATE}_step${N}.ptstate', sh)
        self.assertIn("lite|full|none", sh)
        self.assertIn("USE_RESUME", sh)
        self.assertIn('[ "$PHASE" = "gate" ] && STATE="${KEEP_STATE:-none}"', sh)   # la sonda de la Tanda 0 no guarda 9 GiB por 6 pasos
        ps = (INFRA / "run.ps1").read_text()
        self.assertIn('--exclude "*.ptstate"', ps)
        self.assertIn("-PromoteState", ps)
        self.assertIn("-ClearOut y -PurgeBucket", sh)                       # documentado: no borran el estado sin -Force

    def test_runner_shell_syntax_is_valid(self):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("sin bash")
        r = subprocess.run([bash, "-n", str(INFRA / "klqat" / "run_klqat.sh")], capture_output=True, text=True, errors="replace")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_preflight_checks_disk_for_the_state(self):
        steps = []
        self.P.disk_check("klqat2b_t2", steps)                              # KEEP_LATENT=1 (lite): disk_gb 150 >= 60 + 9
        self.P.disk_check("klqat2b_t0", steps)                              # sonda: no aplica
        self.assertTrue(all(s["ok"] for s in steps))


class TestKlqat4bTanda0(unittest.TestCase):
    """Tanda 0 del 4B: tanda NUEVA (proyecto y bucket propios; no se reutiliza ni se toca terraform), barrido de micro_rows y SIZE=4b en el runner."""

    def test_tfvars_is_a_new_tanda_with_a_bounded_cost(self):
        t = (INFRA / "tandas" / "klqat4b_t0.tfvars").read_text(encoding="utf-8")
        self.assertIn('tanda                       = "klqat4b"', t)          # distinta de klqat2b: el 2B se cierra antes con -PurgeBucket
        self.assertIn("# model_size = 4b", t)
        self.assertIn("# keep_bucket = true", t)
        self.assertNotIn("out_name", t)                                       # sin variables nuevas de terraform
        g = lambda k: float(re.search(rf"^\s*{k}\s*=\s*([\d.]+)", t, re.M).group(1))
        worst = 0.047775 * math.ceil(g("max_minutes") + g("boot_overhead_minutes"))
        self.assertLessEqual(worst, g("max_eur") + 1e-9)
        self.assertLessEqual(g("max_eur"), 2.5)
        self.assertIn("SIZE=4b", t)
        self.assertIn("PHASE=gate", t)                                        # sonda, no entrenamiento
        self.assertIn("MICRO_SWEEP='4 8 16'", t)
        self.assertIn("--tok-s-floor 100", t)                                 # el suelo de 1500 tok/s del 2B abortaria la sonda del 4B

    def test_runner_supports_size_and_the_sweep(self):
        sh = (INFRA / "klqat" / "run_klqat.sh").read_text(encoding="utf-8")
        self.assertIn('SIZE="${SIZE:-2b}"', sh)                               # el 2B sigue siendo el defecto
        self.assertIn("qwen35_${SIZE}_n3a1_stage", sh)
        self.assertIn('[ "$SIZE" = 4b ] && echo scales', sh)                  # el 4B no cabe con el embedding entrenable
        self.assertIn("MICRO_SWEEP", sh)
        self.assertIn('rm -f "$SW"/pack_*.safetensors "$SW"/resume.pt', sh)   # las sondas no dejan packs de 3,9 GiB en el bucket
        self.assertIn("klqat_run_sweep", sh)                                  # fail-fast: ascendente y se detiene en el primer fallo
        self.assertIn("NO se prueban tamanos mayores", sh)                    # (antes "se continua con la siguiente": la Tanda 0 siguio con 8 y 16 tras el OOM de 4)

    def test_stage_uploads_with_chunks_that_respect_the_1000_part_limit(self):
        ps = (INFRA / "run.ps1").read_text(encoding="utf-8")
        self.assertIn("multipart_chunksize = 64MB", ps)                       # 8 MiB por defecto => > 7,8 GiB falla en la parte 1001 (Scaleway: max 1000 partes)
        self.assertIn("AWS_CONFIG_FILE", ps)                                  # config propia, no ~/.aws/config
        self.assertIn("1000 * 64MB", ps)                                      # y se niega a subir algo que no cabria
        self.assertLess(8.4 * 1024 / 64, 1000)                                # los GGUF del 4B (8,4 GiB) caben con holgura en 64 MiB

    def test_stage_picks_the_model_dir_from_the_tfvars_comment(self):
        ps = (INFRA / "run.ps1").read_text(encoding="utf-8")
        self.assertIn("model_size", ps)
        prof = json.loads((INFRA / "families" / "qwen35.json").read_text(encoding="utf-8"))
        self.assertIn("qwen35_{size}_n3a1_stage", prof["model_stage_dir"])    # el modelo sale del perfil (antes estaba escrito a mano en run.ps1)
        tf = (INFRA / "main.tf").read_text(encoding="utf-8") + (INFRA / "variables.tf").read_text(encoding="utf-8")
        self.assertNotIn("out_name", tf)                                      # terraform sin tocar para el 4B


class TestFamilyProfiles(unittest.TestCase):
    """Modularizacion por familia de modelo: run.ps1 lee families/<familia>.json; qwen35 reproduce el comportamiento historico y gemma4 tiene el suyo."""

    def prof(self, name):
        return json.loads((INFRA / "families" / f"{name}.json").read_text(encoding="utf-8"))

    def test_qwen35_profile_is_the_historic_behaviour(self):
        p = self.prof("qwen35")
        self.assertEqual(p["data_dir"], "../../b3_1_hadamard_bonsai/data/klqat_2b")
        self.assertEqual(p["model_files"], ["T.gguf", "S_rot.gguf", "tokenizer.json", "parity_report.json"])
        self.assertEqual((p["model_pass"]["file"], p["model_pass"]["field"], p["model_pass"]["equals"]), ("parity_report.json", "pass", True))
        self.assertEqual((p["data_pass"]["file"], p["data_pass"]["field"], p["data_pass"]["equals"]), ("data_verification.json", "pass", True))
        self.assertEqual((p["bundle_dir"], p["preflight_file"], p["default_size"]), ("bundle_klqat", "preflight_ok.json", "2b"))
        self.assertNotIn("terraform_workspace", p)                           # el 4B/2B siguen en el workspace `default`: su state no se mueve

    def test_gemma4_profile_has_its_own_inputs_bundle_preflight_and_workspace(self):
        p = self.prof("gemma4")
        self.assertEqual(p["terraform_workspace"], "klqatgemma4")
        self.assertEqual((p["bundle_dir"], p["preflight_file"]), ("bundle_gemma4", "preflight_ok_gemma4.json"))   # no pisa el preflight ni el bundle del 4B
        self.assertEqual(p["data_pass"]["field"], "rows_with_32gram_overlap")
        self.assertEqual(p["data_pass"]["equals"], 0)
        self.assertEqual(p["model_pass"]["file"], "stage_report.json")
        for k in ("model_stage_dir", "data_dir", "runner", "bundle_builder", "preflight_cmd"):
            self.assertIn(k, p)
        self.assertTrue((INFRA / p["bundle_builder"]).exists() and (INFRA / p["runner"]).exists())

    def test_run_ps1_is_driven_by_the_profile_and_guards_the_state(self):
        ps = (INFRA / "run.ps1").read_text(encoding="utf-8")
        for needle in ("model_family", r"families\$Family.json", "$Prof.model_files", "$Prof.preflight_file", "$Prof.bundle_dir", "Assert-SameTandaInState",
                       "TF_WORKSPACE", "terraform_workspace", "Get-StatePath"):
            self.assertIn(needle, ps, needle)
        self.assertNotIn("terraform workspace select", ps)                    # `select` persiste en .terraform/environment y desviaria otras familias
        self.assertNotIn("terraform workspace new", ps)

    def test_run_ps1_parses_and_the_guard_does_not_call_terraform(self):
        ps = (INFRA / "run.ps1").read_text(encoding="utf-8")
        guard = ps[ps.index("function Assert-SameTandaInState"):ps.index("if ($Preflight) {")]
        for cmd in ("& terraform", "terraform show", "Get-Res", "Invoke-Tf"):
            self.assertNotIn(cmd, guard)                                      # lee el JSON del state: rapido y sin red


class TestKlqatGemma4Tanda0(unittest.TestCase):
    """Tanda 0 de Gemma 4 E2B: tanda NUEVA con workspace propio; el 4B (state `default`) no se toca."""

    def test_tfvars_is_a_new_bounded_tanda(self):
        t = (INFRA / "tandas" / "klqat_gemma4_t0.tfvars").read_text(encoding="utf-8")
        self.assertIn('tanda                       = "klqatgemma4"', t)       # distinta de klqat4b
        self.assertIn("# model_family = gemma4", t)
        self.assertIn("# model_size = e2b", t)
        self.assertIn("# keep_bucket = true", t)
        self.assertIn('bundle_dir                  = "./bundle_gemma4"', t)
        self.assertNotIn("out_name", t)
        g = lambda k: float(re.search(rf"^\s*{k}\s*=\s*([\d.]+)", t, re.M).group(1))
        worst = 0.047775 * math.ceil(g("max_minutes") + g("boot_overhead_minutes"))
        self.assertLessEqual(worst, g("max_eur") + 1e-9)
        self.assertLessEqual(g("max_eur"), 2.7)
        self.assertIn("PHASE=gate", t)                                        # sonda, no entrenamiento
        sweep = re.search(r"MICRO_SWEEP='([\d ]+)'", t).group(1).split()
        self.assertNotIn("16", sweep)                                         # la estimacion analitica de micro_rows 16 pasa de 80 GiB
        self.assertIn("--tok-s-floor 100", t)
        self.assertIn("--gate-seconds", t)

    def test_runner_is_gemma_specific_and_does_not_need_fla(self):
        sh = (INFRA / "klqat" / "run_gemma4.sh").read_text(encoding="utf-8")
        self.assertIn("gemma4_${SIZE}_klqat_stage", sh)
        self.assertIn("--probe", sh)                                          # las sondas no guardan estado ni evaluan el paso 0
        self.assertIn("MICRO_SWEEP", sh)
        self.assertIn("se continua con la siguiente", sh)                     # un OOM de una sonda no aborta las demas
        for banned in ("import fla", "flash-linear", "--require-fla", "--gdn-backend", "--v-order", "--embd-mode"):
            self.assertNotIn(banned, sh)                                      # opciones del entrenador de Qwen que el de Gemma no tiene
        req = (INFRA / "klqat" / "requirements_gemma4.txt").read_text(encoding="utf-8")
        self.assertNotIn("flash-linear-attention", req.replace("SIN transformers ni flash-linear-attention", ""))
        self.assertNotIn("transformers==", req)
        bash = shutil.which("bash")
        if bash:
            r = subprocess.run([bash, "-n", str(INFRA / "klqat" / "run_gemma4.sh")], capture_output=True, text=True, errors="replace")
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_bundle_is_separate_from_the_4b_one_and_imports_without_fla(self):
        r = subprocess.run([sys.executable, str(INFRA / "make_bundle_gemma4.py"), "--check"], capture_output=True, text=True, errors="replace", timeout=120)
        if not (INFRA / "bundle_gemma4" / "bundle_manifest.json").exists():
            self.skipTest("bundle_gemma4 no construido (python make_bundle_gemma4.py)")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        files = {p.name for p in (INFRA / "bundle_gemma4").iterdir()}
        for f in ("gemma4_klqat_train.py", "run_gemma4.sh", "requirements_gemma4.txt", "klqat_train.py", "bundle_manifest.json"):
            self.assertIn(f, files)
        self.assertNotIn("run_klqat.sh", files)                               # no mezcla el runner de Qwen

if __name__ == "__main__":
    unittest.main()
