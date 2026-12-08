#!/usr/bin/env python3
"""Exportador de CERO FUGA del KL-QAT de Qwen3.5 con RAM acotada (un tensor cada vez). 0 EUR.

    python tools/qwen_export_lowmem.py --pack OUT/pack_best.safetensors --template-gguf S_rot.gguf --out qat_F16.gguf [--report r.json]

Hace lo MISMO que `klqat_export.export` (mismas comprobaciones, mismo GGUF de salida: ver tests/test_qwen_export_lowmem.py, byte a byte) pero sin construir los 201 tensores del 4B en
fp16 a la vez (~7-8 GiB) ni cargar el pack entero (~4 GiB) en RAM: el pack se lee con `safe_open` (un tensor al pedirlo), `write_gguf_from_dict` consume los tensores de uno en uno y la
comprobacion de cero fugas del fichero de SALIDA se hace por trozos de filas (el embedding del 4B tiene 635 M de parametros). Pico de RAM ~ un tensor grande (< 1,5 GiB) en vez de > 12 GiB.
No modifica `klqat_export.py` ni nada del paquete que se sube a la H100.
"""
from __future__ import annotations

import os

os.environ["USE_HUB_KERNELS"] = "NO"
os.environ.setdefault("PYTHONUTF8", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from collections.abc import Mapping  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "b3_1_hadamard_bonsai" / "artifacts" / "qat_handoff_2b_4b"
sys.path.insert(0, str(PKG))

from klqat_paths import ensure_paths  # noqa: E402

ensure_paths()
import n3a1_config  # noqa: E402
from gptq_ternary import GGUFTensorStore, write_gguf_from_dict  # noqa: E402
from klqat_export import BLOCK, F16_TYPE, F32_TYPE, GROUP, kv_fingerprint, pq2_0_reference_roundtrip, read_widths  # noqa: E402

CHUNK_ROWS = 8192


class LazyPack(Mapping):
    """pack safetensors como Mapping nombre -> ndarray: cada tensor se lee al pedirlo."""

    def __init__(self, path: Path):
        from safetensors import safe_open
        self._f = safe_open(str(path), framework="np")
        self._keys = sorted(self._f.keys())

    def __getitem__(self, k):
        return self._f.get_tensor(k)

    def __iter__(self):
        return iter(self._keys)

    def __len__(self):
        return len(self._keys)

    def shape(self, k) -> tuple[int, ...]:
        return tuple(self._f.get_slice(k).get_shape())


class LazyRot(Mapping):
    """{nombre GGUF: array}: los ternarios como q*d EXACTO en fp16 (mismas aserciones que `pack_to_rot_tensors`), el resto en fp32. Todo bajo demanda."""

    def __init__(self, pack: LazyPack):
        self.pack = pack
        self.qnames = [k[:-2] for k in pack if k.endswith(".q")]
        self.others = [k for k in pack if not k.endswith(".q") and not k.endswith(".d")]
        self._order = sorted(self.qnames + self.others)

    def __iter__(self):
        return iter(self._order)

    def __len__(self):
        return len(self._order)

    def shape_of(self, name) -> tuple[int, ...]:
        return self.pack.shape(name + ".q") if name in self.qnames else self.pack.shape(name)

    def __getitem__(self, name):
        if name not in self.qnames:
            return self.pack[name].astype(np.float32)
        q, d = self.pack[name + ".q"], self.pack[name + ".d"]
        assert q.dtype == np.int8 and d.dtype == np.float16, f"{name}: pack dtypes must be int8/float16"
        out_f, in_f = q.shape
        assert in_f % GROUP == 0 and d.shape == (out_f, in_f // GROUP), f"{name}: d shape {d.shape} vs q {q.shape}"
        assert set(np.unique(q).tolist()) <= {-1, 0, 1}, f"{name}: q outside {{-1,0,1}}"
        assert np.isfinite(d).all() and (d >= 0).all(), f"{name}: d must be finite and >= 0"
        w = q.astype(np.float32).reshape(out_f, in_f // GROUP, GROUP) * d.astype(np.float32)[..., None]
        w16 = w.astype(np.float16)
        assert np.array_equal(w16.astype(np.float32), w), f"{name}: q*d is not exactly representable in fp16"
        return w16.reshape(out_f, in_f)


def leak_self_check_chunked(store_out: GGUFTensorStore, qnames: list[str], pack: LazyPack) -> dict:
    """Igual que `klqat_export.leak_self_check` (dequant(PQ2_0(w)) == w para TODOS los grupos del fichero de salida y niveles == pack), por trozos de filas."""
    bad_groups = bad_pack = n_groups = n_zero_groups = 0
    max_abs = 0.0
    bad_names = []
    for name in qnames:
        w_all = store_out.get_numpy(name)
        assert w_all.dtype == np.float16, f"{name}: output tensor dtype {w_all.dtype} != float16"
        q_all, d_all = pack[name + ".q"], pack[name + ".d"].astype(np.float32)
        rows = w_all.shape[0]
        ok_all, leak_here = True, False
        for r0 in range(0, rows, CHUNK_ROWS):
            w = np.asarray(w_all[r0:r0 + CHUNK_ROWS])
            deq = pq2_0_reference_roundtrip(w)
            wf = w.astype(np.float32)
            diff = np.abs(deq - wf)
            max_abs = max(max_abs, float(diff.max()))
            g = diff.reshape(w.shape[0], -1, GROUP).max(-1)
            bad_groups += int((g > 0).sum())
            n_groups += int(g.size)
            leak_here |= bool((g > 0).any())
            q, d = q_all[r0:r0 + w.shape[0]], d_all[r0:r0 + w.shape[0]]
            wg = wf.reshape(w.shape[0], -1, GROUP)
            nz = (q.reshape(w.shape[0], -1, GROUP) != 0).any(-1)
            n_zero_groups += int((~nz).sum())
            ok_all &= bool(np.array_equal(np.sign(wf).astype(np.int8), q) and np.array_equal(np.abs(wg).max(-1), np.where(nz, d, 0.0)))
        if not ok_all:
            bad_pack += 1
        if leak_here or not ok_all:
            bad_names.append(name)
    return {"tensors": len(qnames), "groups": n_groups, "all_zero_groups": n_zero_groups, "groups_with_leak": bad_groups, "max_abs_roundtrip_diff": max_abs,
            "tensors_not_matching_pack": bad_pack, "bad_tensors": bad_names[:8], "zero_leak": bad_groups == 0 and bad_pack == 0,
            "model_of_quantizer": "numpy port of quantize_row_pq2_0_ref/dequantize_row_pq2_0 (prism-src ggml-quants.c, d = amax)"}


def export_lowmem(pack_path: Path, template: Path, out: Path, report: Path | None = None) -> dict:
    pack = LazyPack(pack_path)
    rot = LazyRot(pack)
    qnames = list(rot.qnames)
    st = GGUFTensorStore(Path(template))
    try:
        by = st.by_name
        missing = sorted(set(rot) - set(by))
        assert not missing, f"pack tensors absent from the template gguf: {missing[:5]}"
        assert "output.weight" not in by, "tied_output=True requires no output.weight"
        for n in qnames:
            assert by[n]["type"] == F16_TYPE, f"{n}: template dtype must be F16 (got type {by[n]['type']})"
            assert tuple(reversed(by[n]["dims"])) == rot.shape_of(n), f"{n}: shape mismatch vs template"
        f32_cast = {n: int(by[n]["type"]) for n in rot if n not in qnames and by[n]["type"] != F32_TYPE}
        kv0, pr0 = kv_fingerprint(st, None), kv_fingerprint(st, "prism")
        widths = read_widths(st)
        from klqat_model import read_prism_signs
        block, signs, wnames = read_prism_signs(st)
        assert block == BLOCK, f"block_size {block} != {BLOCK}"
        meta = {k: v for k, _, v in st.hdr["kv"]}
        assert meta.get("prism.hadamard.version") == 2, "prism.hadamard version must be 2"
        assert bool(meta.get("prism.hadamard.tied_output")) is True, "tied_output must be True"
        n3a1_config.assert_special_tokens_in_vocab(meta["tokenizer.ggml.tokens"][1])
        write_gguf_from_dict(st, Path(out), rot, wnames, widths, signs, block)
    finally:
        st.close()
    so = GGUFTensorStore(Path(out))
    try:
        kv1, pr1 = kv_fingerprint(so, None), kv_fingerprint(so, "prism")
        non_prism_changed = sorted(k for k in set(kv0) | set(kv1) if not k.startswith("prism") and kv0.get(k) != kv1.get(k))
        prism_changed = sorted(k for k in set(pr0) | set(pr1) if pr0.get(k) != pr1.get(k))
        assert not non_prism_changed, f"non-prism metadata changed: {non_prism_changed[:5]}"
        assert not prism_changed, f"prism.hadamard.* metadata changed: {prism_changed[:5]}"
        meta1 = {k: v for k, _, v in so.hdr["kv"]}
        n3a1_config.assert_special_tokens_in_vocab(meta1["tokenizer.ggml.tokens"][1])
        assert "output.weight" not in so.by_name
        for n in rot:
            if n.endswith(("ssm_alpha.weight", "ssm_beta.weight")):
                assert so.by_name[n]["type"] == by[n]["type"], f"{n}: exported type {so.by_name[n]['type']} != template type {by[n]['type']}"
        leak = leak_self_check_chunked(so, qnames, pack)
        n_prism = len(pr1)
    finally:
        so.close()
    rep = {"out": Path(out).name, "ternary_tensors": len(qnames), "f32_tensors_in_pack": len(rot) - len(qnames), "template_non_f32_cast_targets": f32_cast, "prism_kv_keys": n_prism,
           "prism_kv_identical_to_template": True, "non_prism_kv_identical": True, "special_tokens_asserted": sorted(n3a1_config.SPECIAL_TOKENS), "leak_self_check": leak,
           "exporter": "tools/qwen_export_lowmem.py (one tensor at a time)", "next": "llama-quantize PQ2_0 + llama-perplexity F16 vs PQ2_0"}
    if report:
        Path(report).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    assert leak["zero_leak"], f"leak self-check FAILED: {leak}"
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--template-gguf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    a = ap.parse_args(argv)
    rep = export_lowmem(a.pack, a.template_gguf, a.out, a.report)
    print(json.dumps({k: rep[k] for k in ("out", "ternary_tensors", "f32_tensors_in_pack")}, indent=1))
    print("leak:", {k: rep["leak_self_check"][k] for k in ("tensors", "groups", "groups_with_leak", "zero_leak")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
