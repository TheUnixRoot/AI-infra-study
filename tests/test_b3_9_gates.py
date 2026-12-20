"""Validación del preregistro de B3.9 (`b3_9_long_context/gates.json`) con el evaluador de B3.5 (R0 de PLAN.md §12)."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "b3_5_qwen4_ladder"))
from ladder import gates as G  # noqa: E402

DOC = G.load(ROOT / "b3_9_long_context" / "gates.json")
LENGTHS = "8k|16k|32k|64k|128k|262k|1m|short"


def _defined(key: str, defs: dict) -> bool:
    """Una clave medida está definida si casa con alguna definición (W, L, A_vs_B, D, X, arm como comodines)."""
    for name in defs:
        for alt in name.split(" / "):
            pat = re.escape(alt)
            for tok in ("W", "L", "A_vs_B", "D", "X", "arm"):
                pat = re.sub(rf"(?<![A-Za-z]){tok}(?![A-Za-z])", r"[^ ]+", pat)
            pat = pat.replace(r"\[\.fp8\]", r"(\.fp8)?")
            if re.fullmatch(pat, key):
                return True
    return False


class TestB39Gates(unittest.TestCase):
    def test_validate(self):
        self.assertEqual(G.validate(DOC), [])

    def test_count(self):
        self.assertEqual(len(DOC["gates"]), 36)

    def test_requires_acyclic_and_backward(self):
        ids = list(DOC["gates"])
        for i, (gid, g) in enumerate(DOC["gates"].items()):
            for r in g.get("requires", []):
                self.assertLess(ids.index(r), i, f"{gid} requiere {r}, que va después")

    def test_every_metric_defined(self):
        defs = DOC["definitions"]
        for gid, g in DOC["gates"].items():
            for c in g["checks"]:
                keys = [c["lhs"]] + ([c["rhs"]["ref"]] if isinstance(c["rhs"], dict) else [])
                for k in keys:
                    self.assertTrue(_defined(k, defs), f"{gid}: {k} sin definición")

    def test_blocked_until_upstream(self):
        v = G.evaluate(DOC, "G3-262K", {}, prior={"G3-FP8": {"passed": True}})
        self.assertEqual(v["status"], "blocked")
        self.assertEqual(v["blocked_by"], "G3-128K")


if __name__ == "__main__":
    unittest.main()
