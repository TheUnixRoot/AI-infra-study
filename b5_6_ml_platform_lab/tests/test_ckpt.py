"""EJERCICIO 4: checkpoint atómico (training/ckpt.py)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _target import LabTestCase, load_training_module, skip_unless


@skip_unless("torch")
class TestAtomicCheckpoint(LabTestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.ckpt = load_training_module("ckpt")
        self.tmp = tempfile.TemporaryDirectory(prefix="b56_ckpt_")
        self.path = Path(self.tmp.name) / "sub" / "latest.pt"

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_returns_none(self):
        self.assertIsNone(self.ckpt.load_checkpoint(self.path))

    def test_round_trip_and_no_leftovers(self):
        state = {"step": 10, "model": {"w": self.torch.arange(4.0)}, "losses": {1: 0.5, 2: 0.25}}
        self.ckpt.save_checkpoint(state, self.path)
        self.ckpt.save_checkpoint({**state, "step": 20}, self.path)          # sobrescribe
        got = self.ckpt.load_checkpoint(self.path)
        self.assertEqual(got["step"], 20)
        self.assertTrue(self.torch.equal(got["model"]["w"], self.torch.arange(4.0)))
        self.assertEqual(got["losses"], {1: 0.5, 2: 0.25})
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["latest.pt"])   # sin temporales

    def test_crash_while_writing_keeps_previous_checkpoint(self):
        self.ckpt.save_checkpoint({"step": 10}, self.path)

        def torn_write(obj, f, *a, **kw):
            f.write(b"medio checkpoint")
            raise OSError("el nodo murió a mitad de la escritura")
        with mock.patch.object(self.ckpt.torch, "save", side_effect=torn_write):
            with self.assertRaises(OSError):
                self.ckpt.save_checkpoint({"step": 20}, self.path)
        self.assertEqual(self.ckpt.load_checkpoint(self.path)["step"], 10)   # el bueno sigue intacto


if __name__ == "__main__":
    unittest.main()
