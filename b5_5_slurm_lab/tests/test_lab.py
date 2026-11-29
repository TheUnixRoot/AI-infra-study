"""Tests sin Slurm: checkpoint/restart del entrenamiento simulado y coherencia de la configuración."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, str(LAB / "jobs" / "train_ckpt.py"), *args],
                          capture_output=True, text=True, encoding="utf-8")


class TestLab(unittest.TestCase):
    def test_reanuda_desde_el_ultimo_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            ck = str(Path(d) / "ck.json")
            r1 = run("--steps", "30", "--ckpt-every", "10", "--ckpt", ck, "--step-seconds", "0", "--stop-after", "15")
            self.assertEqual(r1.returncode, 1)
            self.assertEqual(json.loads(Path(ck).read_text())["step"], 10, "el último checkpoint antes del fallo es el paso 10")
            r2 = run("--steps", "30", "--ckpt-every", "10", "--ckpt", ck, "--step-seconds", "0")
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertIn("reanudo desde el paso 10", r2.stdout)
            self.assertEqual(json.loads(Path(ck).read_text())["step"], 30)

    def test_configuracion_coherente(self):
        r = subprocess.run([sys.executable, str(LAB / "tools" / "check_conf.py")], capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
