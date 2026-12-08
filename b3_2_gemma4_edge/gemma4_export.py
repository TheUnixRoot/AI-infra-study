#!/usr/bin/env python3
"""Exportador de CERO FUGA del estudiante de Gemma 4 (Fase B, gate 4). 0 EUR.

estudiante (latentes + escalas) -> pack (niveles int8 + escalas fp16) -> GGUF F16 rotado -> `pq2_guard.py quantize` -> PQ2_0

El GGUF F16 rotado lo escribe `apply_hadamard_gguf(..., replace_rot=...)` (el mismo codigo del gate de identidad y de la GPTQ N3A-1.5): cada uno de los
lineales del decoder se escribe tal cual en la base rotada con valores EXACTOS {-d, 0, +d} (d en la rejilla fp16), de modo que `llama-quantize --tensor-type
... pq2_0` (d = amax del grupo) los recupera sin cambio. `leak_check` lo demuestra con el port numpy de `quantize_row_pq2_0_ref` para TODOS los grupos.
Los protegidos (token_embd, PLE, normas) los copia apply_hadamard intactos; en el despliegue pasan a Q6_K con `pq2_guard.py` (guarda explicita, ver README).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gemma4_student import GROUP, Gemma4Student  # noqa: E402
from klqat_export import pq2_0_reference_roundtrip  # noqa: E402


def student_pack(st: Gemma4Student) -> dict[str, np.ndarray]:
    """name.q (int8 [out,in]) y name.d (fp16 [out,in/128]) de cada lineal entrenable: la representacion exacta del modelo."""
    out: dict[str, np.ndarray] = {}
    for n in st.latents:
        q, d = st.levels(n)
        out[n + ".q"] = q.cpu().numpy().astype(np.int8)
        out[n + ".d"] = d.cpu().numpy().astype(np.float16)
    return out


def pack_effective(pack: dict[str, np.ndarray], names: list[str]) -> dict[str, np.ndarray]:
    """Pesos efectivos en la base rotada a partir del pack: q * d (fp32, exacto en fp16)."""
    eff = {}
    for n in names:
        q, d = pack[n + ".q"].astype(np.float32), pack[n + ".d"].astype(np.float32)
        eff[n] = (q.reshape(q.shape[0], -1, GROUP) * d[..., None]).reshape(q.shape)
    return eff


def leak_check(eff: dict[str, np.ndarray]) -> dict:
    """dequant(PQ2_0(w)) == w bit a bit para cada grupo de cada lineal (w en fp16, como en el GGUF)."""
    bad = groups = 0
    max_abs = 0.0
    bad_names = []
    for n, w32 in eff.items():
        w = w32.astype(np.float16)
        assert np.array_equal(w.astype(np.float32), w32), f"{n}: los pesos efectivos no son exactos en fp16 (la escala no esta en la rejilla fp16)"
        diff = np.abs(pq2_0_reference_roundtrip(w) - w.astype(np.float32))
        g = diff.reshape(w.shape[0], -1, GROUP).max(-1)
        bad += int((g > 0).sum())
        groups += int(g.size)
        max_abs = max(max_abs, float(diff.max()))
        if (g > 0).any():
            bad_names.append(n)
    return {"tensors": len(eff), "groups": groups, "groups_with_leak": bad, "max_abs_roundtrip_diff": max_abs, "bad_tensors": bad_names[:8], "zero_leak": bad == 0}


def export_rotated_gguf(eff: dict[str, np.ndarray], original: Path, out: Path, seed: int, block: int | None, tmpdir: Path) -> dict:
    """Escribe el F16 rotado: original + signos (seed, bloque) + los lineales sustituidos por `eff` (ya en la base rotada)."""
    from apply_hadamard_gemma4 import apply_hadamard_gguf
    tmpdir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for n, w in eff.items():
        p = tmpdir / (n.replace(".", "_") + ".npy")
        np.save(p, w.astype(np.float32))
        paths[n] = p
    info = apply_hadamard_gguf(Path(original), Path(out), "hadamard", block, seed, False, None, replace_rot=paths)
    for p in paths.values():
        p.unlink(missing_ok=True)
    return info


def main() -> int:
    from safetensors.numpy import load_file
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, required=True, help="pack_*.safetensors del entrenamiento (name.q / name.d)")
    ap.add_argument("--original", type=Path, required=True, help="GGUF F16 ORIGINAL (sin rotar) del que salio el estudiante")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42, help="la MISMA semilla (signos) con la que se roto el warm start")
    ap.add_argument("--block-size", type=int, default=None)
    ap.add_argument("--report", type=Path, default=None)
    a = ap.parse_args()
    pack = load_file(str(a.pack))
    names = sorted(k[:-2] for k in pack if k.endswith(".q"))
    eff = pack_effective(pack, names)
    chk = leak_check(eff)
    if not chk["zero_leak"]:
        print(json.dumps(chk, indent=1))
        raise SystemExit("EXPORT ABORTADO: el pack tiene grupos que PQ2_0 no reproduce")
    info = export_rotated_gguf(eff, a.original, a.out, a.seed, a.block_size, a.out.parent / ".gemma4_export_tmp")
    rep = {"leak_self_check": chk, "hadamard": {k: info.get(k) for k in ("mode", "block_size", "version", "sign_mode", "rotated_tensors")}, "out": a.out.name,
           "next": "python b3_2_gemma4_edge/pq2_guard.py quantize -i <out> -o <PQ2_0.gguf>  (205 PQ2_0 + protegidos en Q6_K, auditado)"}
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
