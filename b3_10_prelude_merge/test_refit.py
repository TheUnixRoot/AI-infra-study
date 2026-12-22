"""Pruebas offline del ajuste cerrado: no toca un alumno idéntico al profesor y acerca uno recortado (en tokens no usados para ajustar)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
import materialize  # noqa: E402
import refit  # noqa: E402
from test_lab import tiny  # noqa: E402


def run(d: Path, ops: dict, drop: list):
    tiny(d / "t")
    tc = lab.Teacher(str(d / "t"), "cpu")
    keep = np.arange(200)
    rng = np.random.default_rng(7)
    with torch.inference_mode():
        plan, _ = lab.run_stats(tc, rng.integers(0, 200, (6, 64)), 64, 48, d, log=lambda *_: None)
        materialize.build(str(d / "t"), plan, d / "s", ops, drop, "none", keep)
        (d / "s" / "keep_ids.json").write_text(json.dumps(keep.tolist()))
        rep = refit.fit(str(d / "t"), str(d / "s"), plan, rng.integers(0, 200, (60, 64)), d / "r", 60, "cpu", log=lambda *_: None)
        held = rng.integers(0, 200, (4, 64))
        res = refit.score(tc, {"antes": str(d / "s"), "despues": str(d / "r")}, held, keep, "cpu", log=lambda *_: None)
    return rep, res


class Resume(unittest.TestCase):
    def test_resume_from_checkpoint_gives_the_same_weights(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            d = Path(d)
            tiny(d / "t")
            keep = np.arange(200)
            rng = np.random.default_rng(7)
            with torch.inference_mode():
                plan, _ = lab.run_stats(lab.Teacher(str(d / "t"), "cpu"), rng.integers(0, 200, (6, 64)), 64, 48, d, log=lambda *_: None)
                materialize.build(str(d / "t"), plan, d / "s", {"ffn": "merge", "head": "merge", "chan": "merge"}, [1], "none", keep)
                (d / "s" / "keep_ids.json").write_text(json.dumps(keep.tolist()))
                ids = rng.integers(0, 200, (24, 64))
                kw = dict(teacher=str(d / "t"), student=str(d / "s"), plan=plan, data=ids, chunks=24, device="cpu", log=lambda *_: None, ckpt_every=1)
                refit.fit(out=d / "full", **kw)
                refit.fit(out=d / "cut", layers=1, **kw)                      # una capa y se para (queda sin checkpoint final)
                calls = []
                real = refit.Acc.solve

                def boom(self):
                    calls.append(1)
                    if len(calls) == 3:                                       # cae durante la segunda capa
                        raise KeyboardInterrupt
                    return real(self)
                refit.Acc.solve = boom
                try:
                    with self.assertRaises(KeyboardInterrupt):
                        refit.fit(out=d / "res", **kw)
                finally:
                    refit.Acc.solve = real
                self.assertTrue((d / "res" / "_ckpt.pt").exists())
                refit.fit(out=d / "res", **kw)
            a, b = lab.Teacher(str(d / "full"), "cpu"), lab.Teacher(str(d / "res"), "cpu")
            for name in a.st.keys():
                self.assertLess(float((a.st.read(name).float() - b.st.read(name).float()).abs().max()), 1e-6, name)


class Refit(unittest.TestCase):
    def test_exact_student_stays_exact(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            _, res = run(Path(d), {}, [])
        self.assertLess(res["antes"]["kl"], 5e-4)          # el alumno se guarda en bf16
        self.assertLess(res["despues"]["kl"], 5e-4)

    def test_cut_student_gets_closer_on_held_out_tokens(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            rep, res = run(Path(d), {"ffn": "merge", "head": "merge", "chan": "merge"}, [1])
        self.assertLess(res["despues"]["kl"], 0.8 * res["antes"]["kl"], (res["antes"]["kl"], res["despues"]["kl"]))
        self.assertEqual(len(rep["capas"]), 2)


if __name__ == "__main__":
    unittest.main()
