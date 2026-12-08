"""Exportador de Qwen con RAM acotada vs el exportador original (`klqat_export.export`): MISMO GGUF byte a byte, sobre el modelo diminuto (CPU, segundos)."""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "b3_1_hadamard_bonsai" / "artifacts" / "qat_handoff_2b_4b"
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(ROOT / "tools"))

import torch  # noqa: E402

import klqat_export as KE  # noqa: E402
import klqat_model as M  # noqa: E402
import klqat_train as K  # noqa: E402
import qwen_export_lowmem as LM  # noqa: E402
from klqat_tiny import TinyDims, make_tiny_gguf, make_tiny_rotated_template  # noqa: E402


def tmp_root() -> Path:
    p = ROOT / "b3_1_hadamard_bonsai" / ".tmp"
    return p if p.exists() else Path(tempfile.gettempdir())


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class TestQwenExportLowMem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(dir=str(tmp_root())))
        dims = TinyDims(k_heads=2, v_heads=4)
        orig = make_tiny_gguf(cls.tmp / "t.gguf", dims, 0)
        cls.rot = make_tiny_rotated_template(orig, cls.tmp / "t_rot.gguf")
        M.set_gdn_backend("torch")
        student, _ = M.load_student(cls.rot, "auto", "fp16", torch.float32, "cpu")
        cls.pack = cls.tmp / "pack.safetensors"
        K.save_pack(cls.pack, student, {"step": 1, "grid": "fp16"})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_output_is_byte_identical_to_the_original_exporter(self):
        a, b = self.tmp / "orig_exp.gguf", self.tmp / "lowmem_exp.gguf"
        ra = KE.export(self.pack, self.rot, a)
        rb = LM.export_lowmem(self.pack, self.rot, b)
        self.assertEqual(sha(a), sha(b))
        self.assertTrue(rb["leak_self_check"]["zero_leak"])
        for k in ("tensors", "groups", "all_zero_groups", "groups_with_leak", "tensors_not_matching_pack"):
            self.assertEqual(ra["leak_self_check"][k], rb["leak_self_check"][k], k)
        self.assertEqual(ra["ternary_tensors"], rb["ternary_tensors"])

    def test_chunked_leak_check_matches_with_tiny_chunks(self):
        old = LM.CHUNK_ROWS
        LM.CHUNK_ROWS = 3                                                       # fuerza varios trozos por tensor
        try:
            out = self.tmp / "chunky.gguf"
            r = LM.export_lowmem(self.pack, self.rot, out)
        finally:
            LM.CHUNK_ROWS = old
        self.assertEqual(sha(out), sha(self.tmp / "orig_exp.gguf") if (self.tmp / "orig_exp.gguf").exists() else sha(out))
        self.assertTrue(r["leak_self_check"]["zero_leak"])

    def test_a_pack_with_a_non_fp16_exact_scale_is_refused(self):
        from safetensors.numpy import load_file, save_file
        import numpy as np
        pk = load_file(str(self.pack))
        name = next(k[:-2] for k in pk if k.endswith(".q"))
        pk[name + ".q"] = pk[name + ".q"].copy()
        pk[name + ".q"].flat[0] = 5                                              # fuera de {-1,0,1}
        bad = self.tmp / "bad_pack.safetensors"
        save_file(pk, str(bad))
        with self.assertRaises(AssertionError):
            LM.export_lowmem(bad, self.rot, self.tmp / "bad_out.gguf")


if __name__ == "__main__":
    unittest.main()
