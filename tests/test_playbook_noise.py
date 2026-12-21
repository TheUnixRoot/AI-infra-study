"""Prueba de la ARITMÉTICA de playbook/calibrate_noise.py con un texto sintético (no son mediciones)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "playbook"))
import calibrate_noise as C  # noqa: E402


class T(unittest.TestCase):
    def test_recovers_chunk_values_from_cumulative_means(self):
        xs = [0.2, 0.4, 0.6, 0.2]
        cum, s, lines = [], 0.0, []
        for k, x in enumerate(xs, 1):
            s += x
            lines.append(f"{k:4d}    10.0000 ±    1.0000    0.01000 ±    0.00100    {s / k:10.5f} ±    0.00100    0.1 ±  0.1    90.0 ±  1.0 %")
        got = C.chunk_klds("\n".join(lines))
        for a, b in zip(got, xs):
            self.assertAlmostEqual(a, b, places=4)

    def test_constant_difference_has_zero_noise(self):
        self.assertAlmostEqual(C.boot_se([0.1] * 50), 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
