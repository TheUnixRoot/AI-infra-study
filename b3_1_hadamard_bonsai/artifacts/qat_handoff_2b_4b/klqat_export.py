#!/usr/bin/env python3
"""Zero-leak exporter: KL-QAT pack -> rotated F16 GGUF that `llama-quantize PQ2_0` maps to PQ2_0 WITHOUT any change.

  python klqat_export.py --pack OUT/pack_best.safetensors --template-gguf N3A1_rot_F16.gguf --out qat_F16.gguf [--report r.json]
  llama-quantize qat_F16.gguf qwen3.5-<size>-N3A1-QAT-PQ2_0.gguf PQ2_0 --output-tensor-type pq2_0 \
      --token-embedding-type pq2_0 --tensor-type ssm_alpha=f32 --tensor-type ssm_beta=f32

Why it is zero-leak by construction: the PrismML quantizer (ggml-quants.c, quantize_row_pq2_0_ref) uses d = amax of each g128
group, stores fp16(d) and q = clamp(round(w / d), -1, 1). Every exported group holds only {-d, 0, +d} with d EXACTLY fp16
(the pack stores q int8 and d fp16 produced by the same `ternary_levels` as the training forward), so amax == d, w/d is
+-1 or 0, and dequant(q) = q * fp16(d) reproduces w bit for bit. Groups whose q are all zero quantise to d = 0 (the same
all-zero weights). The self-check below re-implements that C routine in numpy (float32 id = 1/d, roundf) and asserts
dequant(quant(w)) == w for every group of every ternary tensor of the OUTPUT file (re-read from disk).
It does NOT replace the real measurement (llama-quantize + llama-perplexity F16 -> PQ2_0 leak < 0.15 PPL) done by the orchestrator.
"""
from __future__ import annotations

import os

os.environ["USE_HUB_KERNELS"] = "NO"
os.environ.setdefault("PYTHONUTF8", "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from klqat_paths import ensure_paths  # noqa: E402

HERE = ensure_paths()
import n3a1_config  # noqa: E402
from gptq_ternary import GGUFTensorStore, write_gguf_from_dict  # noqa: E402

GROUP = n3a1_config.GROUP_SIZE
BLOCK = n3a1_config.HADAMARD_BLOCK
F16_TYPE, F32_TYPE = 1, 0


def pq2_0_reference_roundtrip(w: np.ndarray, group: int = GROUP) -> np.ndarray:
    """numpy port of quantize_row_pq2_0_ref + dequantize_row_pq2_0 (ggml-quants.c). w: [out, in] float -> dequantised float32."""
    out_f, in_f = w.shape
    x = w.astype(np.float32).reshape(out_f, in_f // group, group)
    d32 = np.abs(x).max(-1)                                            # amax (fp32)
    with np.errstate(divide="ignore"):
        idv = np.where(d32 > 0, np.float32(1.0) / d32, np.float32(0.0)).astype(np.float32)
    r = x * idv[..., None]
    q = np.clip((np.sign(r) * np.floor(np.abs(r) + np.float32(0.5))).astype(np.int32) + 1, 0, 3) - 1   # roundf: half away from zero
    d16 = d32.astype(np.float16).astype(np.float32)                    # y[i].d = fp32 -> fp16
    return (q.astype(np.float32) * d16[..., None]).reshape(out_f, in_f)


def _norm_kv(v) -> bytes:
    if isinstance(v, bytes):
        return v
    if isinstance(v, tuple):
        return b"T" + _norm_kv(v[0]) + b"|" + _norm_kv(v[1])
    if isinstance(v, (list, np.ndarray)):
        return b"[" + b",".join(_norm_kv(x) for x in list(v)) + b"]"
    return repr(v).encode()


def kv_fingerprint(store: GGUFTensorStore, prefix: str | None) -> dict[str, str]:
    out = {}
    for k, t, v in store.hdr["kv"]:
        if prefix is None or k == prefix or k.startswith(prefix + "."):
            out[k] = hashlib.sha256(str(t).encode() + _norm_kv(v)).hexdigest()
    return out


def read_widths(store: GGUFTensorStore) -> list[int]:
    kv = {k: v for k, _, v in store.hdr["kv"]}
    return [int(x) for x in np.frombuffer(kv["prism.hadamard.sign_widths"][1], dtype="<i4").tolist()]


def pack_to_rot_tensors(pack: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], list[str]]:
    """pack (<name>.q int8, <name>.d fp16, other fp32) -> {gguf name: array} with ternary tensors as exact fp16 q * d."""
    rot, qnames = {}, []
    for k in sorted(pack):
        if k.endswith(".q"):
            name = k[:-2]
            q, d = pack[k], pack[name + ".d"]
            assert q.dtype == np.int8 and d.dtype == np.float16, f"{name}: pack dtypes must be int8/float16"
            out_f, in_f = q.shape
            assert in_f % GROUP == 0 and d.shape == (out_f, in_f // GROUP), f"{name}: d shape {d.shape} vs q {q.shape}"
            assert set(np.unique(q).tolist()) <= {-1, 0, 1}, f"{name}: q outside {{-1,0,1}}"
            assert np.isfinite(d).all() and (d >= 0).all(), f"{name}: d must be finite and >= 0"
            w = q.astype(np.float32).reshape(out_f, in_f // GROUP, GROUP) * d.astype(np.float32)[..., None]
            w16 = w.astype(np.float16)
            assert np.array_equal(w16.astype(np.float32), w), f"{name}: q*d is not exactly representable in fp16"
            rot[name] = w16.reshape(out_f, in_f)
            qnames.append(name)
        elif not k.endswith(".d"):
            rot[k] = pack[k].astype(np.float32)
    return rot, qnames


def leak_self_check(store_out: GGUFTensorStore, qnames: list[str], pack: dict[str, np.ndarray]) -> dict:
    """Re-read the OUTPUT gguf and prove dequant(PQ2_0(w)) == w for every ternary tensor (bit-exact), and that the recovered
    levels equal the pack's q/d."""
    bad_groups = bad_pack = n_groups = n_zero_groups = 0
    max_abs = 0.0
    bad_names = []
    for name in qnames:
        w = np.asarray(store_out.get_numpy(name))
        assert w.dtype == np.float16, f"{name}: output tensor dtype {w.dtype} != float16"
        deq = pq2_0_reference_roundtrip(w)
        wf = w.astype(np.float32)
        diff = np.abs(deq - wf)
        max_abs = max(max_abs, float(diff.max()))
        g = diff.reshape(w.shape[0], -1, GROUP).max(-1)
        bad_groups += int((g > 0).sum())
        n_groups += int(g.size)
        q, d = pack[name + ".q"], pack[name + ".d"].astype(np.float32)
        wg = wf.reshape(w.shape[0], -1, GROUP)
        nz = (q.reshape(w.shape[0], -1, GROUP) != 0).any(-1)
        n_zero_groups += int((~nz).sum())
        ok = np.array_equal(np.sign(wf).astype(np.int8), q) and np.array_equal(np.abs(wg).max(-1), np.where(nz, d, 0.0))
        if not ok:
            bad_pack += 1
        if (g > 0).any() or not ok:
            bad_names.append(name)
    return {"tensors": len(qnames), "groups": n_groups, "all_zero_groups": n_zero_groups, "groups_with_leak": bad_groups,
            "max_abs_roundtrip_diff": max_abs, "tensors_not_matching_pack": bad_pack, "bad_tensors": bad_names[:8],
            "zero_leak": bad_groups == 0 and bad_pack == 0,
            "model_of_quantizer": "numpy port of quantize_row_pq2_0_ref/dequantize_row_pq2_0 (prism-src ggml-quants.c, d = amax)"}


def export(pack_path: Path, template: Path, out: Path, report: Path | None = None) -> dict:
    from safetensors.numpy import load_file
    pack = load_file(str(pack_path))
    rot, qnames = pack_to_rot_tensors(pack)
    st = GGUFTensorStore(Path(template))
    try:
        by = st.by_name
        names_in = {n for n in rot}
        missing = sorted(names_in - set(by))
        assert not missing, f"pack tensors absent from the template gguf: {missing[:5]}"
        assert "output.weight" not in by, "tied_output=True requires no output.weight"
        for n in qnames:
            assert by[n]["type"] == F16_TYPE, f"{n}: template dtype must be F16 (got type {by[n]['type']})"
            assert tuple(reversed(by[n]["dims"])) == rot[n].shape, f"{n}: shape mismatch vs template"
        f32_cast = {n: int(by[n]["type"]) for n in rot if n not in qnames and by[n]["type"] != F32_TYPE}
        kv0 = kv_fingerprint(st, None)
        pr0 = kv_fingerprint(st, "prism")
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
        kv1 = kv_fingerprint(so, None)
        pr1 = kv_fingerprint(so, "prism")
        non_prism_changed = sorted(k for k in set(kv0) | set(kv1) if not k.startswith("prism") and kv0.get(k) != kv1.get(k))
        prism_changed = sorted(k for k in set(pr0) | set(pr1) if pr0.get(k) != pr1.get(k))
        assert not non_prism_changed, f"non-prism metadata changed: {non_prism_changed[:5]}"
        assert not prism_changed, f"prism.hadamard.* metadata changed: {prism_changed[:5]}"
        meta1 = {k: v for k, _, v in so.hdr["kv"]}
        n3a1_config.assert_special_tokens_in_vocab(meta1["tokenizer.ggml.tokens"][1])
        assert "output.weight" not in so.by_name
        for n in rot:
            if n.endswith(("ssm_alpha.weight", "ssm_beta.weight")):
                # ORCHESTRATOR FIX (2026-12-07, found by the real-weights round trip): the F32 requirement of the 2B contract applies to the PQ2_0
                # FILE and is enforced by `llama-quantize --tensor-type ssm_alpha=f32 --tensor-type ssm_beta=f32`; the F16 export must keep the
                # TEMPLATE's type (F16 in the real N3A-1 GGUF; the old assertion demanded F32 here and could never pass on real weights).
                assert so.by_name[n]["type"] == by[n]["type"], f"{n}: exported type {so.by_name[n]['type']} != template type {by[n]['type']}"
        leak = leak_self_check(so, qnames, pack)
        n_prism = len(pr1)
    finally:
        so.close()
    rep = {"out": Path(out).name, "ternary_tensors": len(qnames), "f32_tensors_in_pack": len(rot) - len(qnames),
           "template_non_f32_cast_targets": f32_cast, "prism_kv_keys": n_prism, "prism_kv_identical_to_template": True,
           "non_prism_kv_identical": True, "special_tokens_asserted": sorted(n3a1_config.SPECIAL_TOKENS),
           "leak_self_check": leak, "next": "llama-quantize PQ2_0 + llama-perplexity F16 vs PQ2_0 (orchestrator, gate leak < 0.15 PPL)"}
    if report:
        Path(report).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    assert leak["zero_leak"], f"leak self-check FAILED: {leak}"
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--template-gguf", type=Path, required=True, help="the N3A-1 rotated F16 GGUF used as warm start (metadata/tokenizer/signs source)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    a = ap.parse_args(argv)
    rep = export(a.pack, a.template_gguf, a.out, a.report)
    print(json.dumps({k: rep[k] for k in ("out", "ternary_tensors", "leak_self_check")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
