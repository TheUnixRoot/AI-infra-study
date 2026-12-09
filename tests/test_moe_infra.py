"""Infraestructura de la familia `moe_gemma4` (poda + healing de Gemma 4 26B-A4B en UNA instancia H100): perfil, tfvars, runner (ventanas de tiempo, sondas, omision) y comprobador previo al -Destroy.
No gasta nada y no usa la GPU ni la red."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INFRA = ROOT / "infra" / "scaleway-train"
B38 = ROOT / "b3_8_gemma4_26b_moe_prune"
TFVARS = INFRA / "tandas" / "moe_gemma4_t0.tfvars"
RUNNER = INFRA / "klqat" / "run_moe_gemma4.sh"


def find_bash() -> str | None:
    for c in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
        if Path(c).exists():
            return c
    w = shutil.which("bash")
    return w if w and "system32" not in w.lower() else None


def sh(script: str) -> str:
    bash = find_bash()
    if bash is None:
        raise unittest.SkipTest("no hay bash (Git Bash)")
    p = subprocess.run([bash, "-c", f'MOE_SOURCE_ONLY=1; source "{RUNNER.as_posix()}"; {script}'], capture_output=True, text=True, errors="replace")
    return p.stdout.strip()


class TestProfileAndTfvars(unittest.TestCase):
    def setUp(self):
        self.prof = json.loads((INFRA / "families" / "moe_gemma4.json").read_text(encoding="utf-8"))
        self.tf = TFVARS.read_text(encoding="utf-8")

    def test_profile_points_at_existing_pieces(self):
        for k in ("bundle_builder", "runner"):
            self.assertTrue((INFRA / self.prof[k]).exists(), k)
        for k in ("family", "terraform_workspace", "bundle_dir", "preflight_file", "preflight_cmd", "model_pass", "data_pass", "model_files", "data_files", "model_stage_dir", "data_dir"):
            self.assertIn(k, self.prof)
        self.assertTrue((INFRA / "preflight_paid_moe_gemma4.py").exists())

    def test_workspace_and_tanda_do_not_collide_with_other_families(self):
        ws = {json.loads(p.read_text(encoding="utf-8")).get("terraform_workspace", "default") for p in (INFRA / "families").glob("*.json") if "moe" not in p.name}
        self.assertNotIn(self.prof["terraform_workspace"], ws | {"default"})
        tandas = set()
        for p in (INFRA / "tandas").glob("*.tfvars"):
            if not p.name.startswith("moe_gemma4"):                              # t0 y t1 de esta familia COMPARTEN tanda a proposito (un solo bucket)
                m = re.search(r'^\s*tanda\s*=\s*"([^"]+)"', p.read_text(encoding="utf-8"), re.M)
                if m:
                    tandas.add(m.group(1))
        mine = re.search(r'^\s*tanda\s*=\s*"([^"]+)"', self.tf, re.M).group(1)
        self.assertNotIn(mine, tandas)

    def test_tfvars_declares_the_family_and_respects_the_limits(self):
        self.assertRegex(self.tf, r"(?m)^#\s*model_family\s*=\s*moe_gemma4")
        mm = int(re.search(r"^\s*max_minutes\s*=\s*(\d+)", self.tf, re.M).group(1))
        boot = int(re.search(r"^\s*boot_overhead_minutes\s*=\s*(\d+)", self.tf, re.M).group(1))
        cap = float(re.search(r"^\s*max_eur\s*=\s*([\d.]+)", self.tf, re.M).group(1))
        self.assertLessEqual(mm, 240)                                           # variables.tf no admite mas
        self.assertGreaterEqual(cap, 0.047775 * (mm + boot) - 1e-9, "max_eur debe cubrir el peor caso")
        self.assertIn("bundle_moe_gemma4", self.tf)

    def test_train_command_is_consistent(self):
        cmd = re.search(r'^\s*train_command\s*=\s*"(.*)"', self.tf, re.M).group(1)
        variants = [int(x) for x in re.search(r"VARIANTS='([\d ]+)'", cmd).group(1).split()]
        self.assertEqual(variants, [37, 24])                                      # las dos variantes decididas
        self.assertTrue(all(8 <= v <= 128 for v in variants), "el minimo es top_k_experts = 8")
        self.assertIn("--tok-s-floor", cmd)
        self.assertIn("--gate-seconds", cmd)
        self.assertTrue(cmd.rstrip().endswith("bash run_moe_gemma4.sh"))
        self.assertIn("PHASE=prune", cmd)


class TestRunner(unittest.TestCase):
    def test_syntax_and_line_endings(self):
        bash = find_bash()
        if bash is None:
            self.skipTest("no hay bash")
        self.assertEqual(subprocess.run([bash, "-n", RUNNER.as_posix()], capture_output=True).returncode, 0)
        self.assertNotIn(bytes([13]), RUNNER.read_bytes())

    def test_runner_does_not_run_offline_and_leaks_nothing(self):
        txt = RUNNER.read_text(encoding="utf-8")
        self.assertIn("unset HF_HUB_OFFLINE", txt)                               # la instancia DEBE poder bajar el 26B
        self.assertNotRegex(txt, r"hf_[A-Za-z0-9]{20,}|[A-Za-z]:\\\\|juanp")

    def test_unhealed_pruned_models_are_kept_in_the_outputs(self):
        txt = RUNNER.read_text(encoding="utf-8")
        self.assertIn('pruned_dir() { echo "$OUT/K$1/pruned"; }', txt)         # en la Tanda 0 la poda se escribe en la salida (se sube al bucket), no en un directorio temporal
        self.assertIn('--out "$(pruned_dir "$K")" --text-only', txt)
        self.assertNotIn('rm -rf "$WORK/pruned', txt)                           # y no se borra: es el "antes" de la comparativa pre/post entrenamiento
        self.assertIn('--model-dir "$(pruned_dir "$K")"', txt)                  # el healing parte exactamente de ese modelo

    def test_prune_phase_measures_bpb_of_the_teacher_and_the_unhealed_plans(self):
        txt = RUNNER.read_text(encoding="utf-8")
        self.assertIn('--bpb-text "wiki=$DATA/eval_wiki.txt:32" "mix=$DATA/mix_text.txt:20"', txt)
        self.assertIn('--bpb-out "$OUT/bpb_eval.json"', txt)
        self.assertIn('--tokenizer "$WORK/orig/tokenizer.json"', txt)
        prof = json.loads((INFRA / "families" / "moe_gemma4.json").read_text(encoding="utf-8"))
        for f in ("eval_wiki.txt", "mix_text.txt"):
            self.assertIn(f, prof["data_files"])                                  # el -Stage los exige y los sube
            self.assertIn(f, txt)                                                 # y el runner comprueba que llegaron

    def test_sweep_is_ascending_and_stops_at_the_first_failure(self):
        out = sh('cb() { [ "$1" -ne 2 ]; }; moe_run_sweep "4 1 2 1" cb >/dev/null; echo "$?|$MOE_SWEEP_RESULTS|$MOE_SWEEP_FAILED|$MOE_SWEEP_SKIPPED"')
        self.assertEqual(out, "1|1:0 2:1|2|4")

    def test_invalid_sweep_list_is_an_infra_error(self):
        self.assertEqual(sh('moe_run_sweep "1 x" true >/dev/null 2>&1; echo $?'), "2")
        self.assertEqual(sh("moe_probe_rc_is_infra 2 && echo si; moe_probe_rc_is_infra 1 || echo no"), "si\nno")

    def test_heal_steps_follow_the_measured_throughput_and_the_cap(self):
        self.assertEqual(sh("moe_heal_steps 30 2000 16 400"), "93")               # int(30*60*2000*0.85 / (16*2048))
        self.assertEqual(sh("moe_heal_steps 600 2000 16 400"), "400")             # tope STEPS_MAX
        self.assertEqual(sh("moe_heal_steps 0 2000 16 400"), "0")

    def test_window_is_split_equally_and_never_negative(self):
        self.assertEqual(sh("moe_variant_window 150 2 6"), "69.0")                # 150/2 - 6
        self.assertEqual(sh("moe_variant_window 150 1 6"), "144.0")               # la ultima variante se lleva todo lo que queda
        self.assertEqual(sh("moe_variant_window 8 2 6"), "0.0")

    def test_a_variant_that_does_not_fit_is_skipped(self):
        out = sh('w=$(moe_variant_window 20 2 6); s=$(moe_heal_steps "$w" 2000 16 400); [ "$s" -lt "$MIN_STEPS" ] && echo "omite:$s" || echo "entrena:$s"')
        self.assertTrue(out.startswith("omite:"), out)


class TestTwoTandas(unittest.TestCase):
    """Tanda 0 (poda + sonda) y Tanda 1 (healing) comparten bucket y no se pisan."""

    def setUp(self):
        self.t0 = TFVARS.read_text(encoding="utf-8")
        self.t1 = (INFRA / "tandas" / "moe_gemma4_t1.tfvars").read_text(encoding="utf-8")

    def _cmd(self, t):
        return re.search(r'^\s*train_command\s*=\s*"(.*)"', t, re.M).group(1)

    def test_phases(self):
        self.assertIn("PHASE=prune", self._cmd(self.t0))
        self.assertIn("PHASE=heal", self._cmd(self.t1))

    def test_same_bucket_name_and_family(self):
        def name(t):
            return re.search(r'^\s*tanda\s*=\s*"([^"]+)"', t, re.M).group(1)
        self.assertEqual(name(self.t0), name(self.t1))
        for t in (self.t0, self.t1):
            self.assertRegex(t, r"(?m)^#\s*model_family\s*=\s*moe_gemma4")

    def test_tanda_0_keeps_the_bucket_and_both_cover_their_worst_case(self):
        self.assertRegex(self.t0, r"(?m)^#\s*keep_bucket\s*=\s*true")
        for t in (self.t0, self.t1):
            mm = int(re.search(r"^\s*max_minutes\s*=\s*(\d+)", t, re.M).group(1))
            boot = int(re.search(r"^\s*boot_overhead_minutes\s*=\s*(\d+)", t, re.M).group(1))
            cap = float(re.search(r"^\s*max_eur\s*=\s*([\d.]+)", t, re.M).group(1))
            self.assertLessEqual(mm, 240)
            self.assertGreaterEqual(cap, 0.047775 * (mm + boot) - 1e-9)

    def test_both_tandas_declare_the_same_variants(self):
        def variants(t):
            return re.search(r"VARIANTS='([\d ]+)'", self._cmd(t)).group(1).split()
        self.assertEqual(variants(self.t0), variants(self.t1))

    def test_tanda_1_does_not_redownload_the_26b_nor_rerun_the_teacher(self):
        txt = RUNNER.read_text(encoding="utf-8")
        self.assertIn('if [ "$PHASE" = "prune" ]; then', txt)
        heal_part = txt[txt.index('  CACHE="$IN/cache"'):]
        self.assertNotIn("snapshot_download", heal_part)
        self.assertNotIn("heal_gemma4_moe.py cache", heal_part)

    def test_promote_script_copies_inside_the_bucket_and_never_deletes(self):
        path = INFRA / "promote_moe.ps1"
        txt = path.read_text(encoding="utf-8")
        self.assertIn("s3 cp", txt)
        self.assertIn("input/pruned/", txt)
        self.assertIn("input/cache/", txt)
        self.assertNotRegex(txt, r"\bs3 rm\b|--delete|Remove-Item|\brb\b")
        ps = shutil.which("powershell")
        if ps is None:
            self.skipTest("no hay powershell")
        cmd = ("$e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile('" + path.as_posix() + "',[ref]$null,[ref]$e); "
               "if ($e.Count) { $e | ForEach-Object { $_.Message }; exit 1 }")
        p = subprocess.run([ps, "-NoProfile", "-Command", cmd], capture_output=True, text=True, errors="replace")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_phase_helper(self):
        self.assertEqual(sh("moe_phase_ok prune && moe_phase_ok heal && ! moe_phase_ok xx && echo ok"), "ok")


class TestVerifyOutputsScript(unittest.TestCase):
    def test_powershell_script_parses(self):
        ps = shutil.which("powershell")
        if ps is None:
            self.skipTest("no hay powershell")
        path = (INFRA / "verify_outputs.ps1").as_posix()
        cmd = f"$e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile('{path}',[ref]$null,[ref]$e); if ($e.Count) {{ $e | ForEach-Object {{ $_.Message }}; exit 1 }}"
        p = subprocess.run([ps, "-NoProfile", "-Command", cmd], capture_output=True, text=True, errors="replace")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_script_checks_sizes_and_pending_multipart_uploads_and_never_deletes(self):
        txt = (INFRA / "verify_outputs.ps1").read_text(encoding="utf-8")
        self.assertIn("list-multipart-uploads", txt)
        self.assertIn(".Length -ne $remote", txt)
        self.assertNotRegex(txt, r"\bs3 rm\b|--delete|Remove-Item|\brb\b")


class TestDiagTanda(unittest.TestCase):
    def test_diag_tfvars_and_runner(self):
        t0 = TFVARS.read_text(encoding="utf-8")
        td = (INFRA / "tandas" / "moe_gemma4_diag.tfvars").read_text(encoding="utf-8")
        self.assertEqual(re.search(r'^\s*tanda\s*=\s*"([^"]+)"', td, re.M).group(1),
                         re.search(r'^\s*tanda\s*=\s*"([^"]+)"', t0, re.M).group(1))
        self.assertRegex(td, r"(?m)^#\s*model_family\s*=\s*moe_gemma4")
        self.assertRegex(td, r"(?m)^#\s*keep_bucket\s*=\s*true")
        mm = int(re.search(r"^\s*max_minutes\s*=\s*(\d+)", td, re.M).group(1))
        boot = int(re.search(r"^\s*boot_overhead_minutes\s*=\s*(\d+)", td, re.M).group(1))
        cap = float(re.search(r"^\s*max_eur\s*=\s*([\d.]+)", td, re.M).group(1))
        self.assertLessEqual(mm, 30)
        self.assertGreaterEqual(cap, 0.047775 * (mm + boot) - 1e-9)
        self.assertIn("PHASE=diag bash run_moe_diag.sh", td)
        dr = INFRA / "klqat" / "run_moe_diag.sh"
        self.assertNotIn(bytes([13]), dr.read_bytes())
        bash = find_bash()
        if bash is not None:
            self.assertEqual(subprocess.run([bash, "-n", dr.as_posix()], capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
