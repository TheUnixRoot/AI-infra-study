#!/usr/bin/env python
"""Build out/Qwen4-9B-v2p-BF16 = the v2 checkpoint with its compact PLE table replaced by a chosen Experiment-1 variant.

Disk-light: shards 2-5 are NTFS hardlinks of v2's (no copy); only shard 1 (layers 0-9 + PLE table, ~4 GiB) is rewritten. v2 is untouched.
  python make_v2p.py --variant B_l32 [--lambdas 8 32 128 512] [--taus 0.3 0.5 0.7]
Variant names: V0b_top1_aug, A_mean, B_l<L>, Bmu_l<L>, C_sharp, D_t<T>_zero, D_t<T>_mean.  Also writes .tmp/ple_table_<variant>.bin.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_9b_local as E  # noqa: E402
import stream_surgery_bf16 as S  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

ROOT, TMP = E.ROOT, E.TMP
V2 = ROOT / "out" / "Qwen4-9B-v2-BF16"
PADDED, HD, N_RAW = 1185792, 128, 1185514


def u16_to_f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def variant_table(st: dict, name: str, chunk: int = 100_000) -> np.ndarray:
    """Full [PADDED,128] BF16 (uint16) table of one variant; padding rows stay zero."""
    mn = re.fullmatch(r"(.+)_norm(\d{3})", name)
    if mn:  # norm-restored variant: rescale each row to (NNN/100) x ||top1 row||
        base, f = variant_table(st, mn.group(1), chunk), int(mn.group(2)) / 100.0
        res = np.zeros_like(base)
        for a in range(0, N_RAW, chunk):
            b = min(a + chunk, N_RAW)
            v = u16_to_f32(base[a:b]).astype(np.float64)
            t = np.linalg.norm(u16_to_f32(st["T1"][a:b]).astype(np.float64), axis=1, keepdims=True)
            v = v * (f * t / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9))
            res[a:b] = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        return res
    out = np.zeros((PADDED, HD), np.uint16)
    nof = np.asarray(st["n_offs"])
    m = re.fullmatch(r"(V0b_top1_aug|A_mean|C_sharp)|B_l(\d+)|Bmu_l(\d+)|D_t([0-9.]+)_(zero|mean)", name)
    if not m:
        raise SystemExit(f"variante desconocida: {name}")
    for a in range(0, N_RAW, chunk):
        b = min(a + chunk, N_RAW)
        sl = np.arange(a, b)
        S1 = st["S1"][a:b].astype(np.float64); sc = st["sum_c"][a:b][:, None]
        T1 = u16_to_f32(st["T1"][a:b]); mean = S1 / np.maximum(sc, 1e-9)
        if name == "V0b_top1_aug":
            v = T1
        elif name == "A_mean":
            v = mean
        elif name == "C_sharp":
            v = st["S2"][a:b].astype(np.float64) / np.maximum(st["sum_c2"][a:b][:, None], 1e-9)
        elif m.group(2):
            v = S1 / (sc + int(m.group(2)))
        elif m.group(3):
            L = int(m.group(3)); head = np.searchsorted(nof, sl, side="right") - 1
            v = (S1 + L * st["mu_h"][head].astype(np.float64)) / (sc + L)
        else:
            p1 = st["max_c"][a:b][:, None] / np.maximum(sc, 1e-9)
            v = np.where(p1 >= float(m.group(4)), T1, 0.0 if m.group(5) == "zero" else mean)
        out[a:b] = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "Qwen4-9B-v2p-BF16")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = a.out.resolve()
    if out == V2.resolve() or (ROOT / "out" / "Qwen4-9B-BF16").resolve() in out.parents or out.name == "Qwen4-9B-BF16":
        raise SystemExit("PROHIBIDO escribir sobre v1 o v2")
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"{out} no esta vacio (--force)")
    z = np.load(TMP / "ple_stats_v2" / "final.npz")
    st = {k: z[k] for k in z.files}
    tbl = variant_table(st, a.variant)
    (TMP / f"ple_table_{a.variant}.bin").write_bytes(tbl.tobytes())
    print(f"tabla {a.variant}: filas no nulas {(tbl[:N_RAW] != 0).any(1).sum():,}/{N_RAW:,}", flush=True)
    idx = json.loads((V2 / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    key = S.PLE_PRE + "ngram_embedding.shard_0.weight"
    shard1 = wm[key]
    out.mkdir(parents=True, exist_ok=True)
    ck = E.Ckpt(V2)
    tensors = {k: ck.get(k) for k, f in wm.items() if f == shard1}
    assert tensors[key].shape == (PADDED, HD)
    tensors[key] = torch.from_numpy(tbl.view(np.int16)).view(torch.bfloat16)
    tmp = out / (shard1 + ".part")
    save_file(tensors, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, out / shard1)
    del tensors
    for f in sorted(set(wm.values()) - {shard1}):
        dst = out / f
        if dst.exists():
            dst.unlink()
        os.link(V2 / f, dst)                                  # same volume: zero extra space
    for f in ("model.safetensors.index.json", "config.json", "generation_config.json", "tiktoken.model", "tokenization_qwen4.py",
              "encoding_qwen4.py", "tokenizer_config.json", "README-tokenizer.md"):
        shutil.copy2(V2 / f, out / f)
    shutil.copytree(V2 / "tokenizer-compat", out / "tokenizer-compat", dirs_exist_ok=True)
    (out / "v2p_provenance.json").write_text(json.dumps({"base": "Qwen4-9B-v2-BF16", "ple_variant": a.variant,
                                                         "note": "only the compact PLE table differs; shards 2-5 are hardlinks"}, indent=1), encoding="utf-8")
    print(f"v2p listo en {out.name}: shard {shard1} reescrito, resto enlazado", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
