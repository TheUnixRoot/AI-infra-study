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

from gemma4_student import GROUP, Gemma4Student, read_block, read_signs, signs_sha256  # noqa: E402
from gguf_io import is_gemma4_decoder_linear, read_gguf_header  # noqa: E402
from klqat_export import pq2_0_reference_roundtrip  # noqa: E402


def student_pack(st: Gemma4Student) -> dict[str, np.ndarray]:
    """name.q (int8 [out,in]) y name.d (fp16 [out,in/128]) de cada lineal entrenable: la representacion exacta del modelo."""
    out: dict[str, np.ndarray] = {}
    for n in st.latents:
        q, d = st.levels(n)
        out[n + ".q"] = q.cpu().numpy().astype(np.int8)
        out[n + ".d"] = d.cpu().numpy().astype(np.float16)
    return out


def save_student_pack(st: Gemma4Student, path: Path, extra_meta: dict | None = None) -> None:
    """Guarda el pack con metadatos que fijan la base rotada: el exportador se niega a escribir con otros signos/bloque/rejilla.
    `extra_meta` (p. ej. paso y KL del entrenamiento) se anade como texto; nunca pisa las claves obligatorias."""
    from safetensors.numpy import save_file
    meta = {"signs_sha256": st.signs_sha, "block": str(st.block), "group": str(st.group), "grid": st.grid, "format": "gemma4-klqat-pack-v1"}
    for k, v in (extra_meta or {}).items():
        meta.setdefault(str(k), str(v))
    save_file(student_pack(st), str(path), metadata=meta)


def load_pack(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    from safetensors import safe_open
    from safetensors.numpy import load_file
    with safe_open(str(path), framework="np") as f:
        meta = dict(f.metadata() or {})
    return load_file(str(path)), meta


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
        leak = ~(g == 0)                                   # NaN (0/0) cuenta como fuga: nunca `g > 0`
        bad += int(leak.sum())
        groups += int(g.size)
        max_abs = max(max_abs, float(np.nanmax(diff)) if np.isfinite(diff).any() else float("inf"))
        if leak.any():
            bad_names.append(n)
    return {"tensors": len(eff), "groups": groups, "groups_with_leak": bad, "max_abs_roundtrip_diff": max_abs, "bad_tensors": bad_names[:8], "zero_leak": bad == 0}


def check_pack_matches_original(pack: dict[str, np.ndarray], meta: dict[str, str], original: Path) -> list[str]:
    """El pack debe cubrir EXACTAMENTE los lineales del decoder del GGUF original, con sus formas, y declarar el mismo grupo/rejilla/formato."""
    hdr = read_gguf_header(Path(original))
    want = {t["name"]: tuple(reversed([int(x) for x in t["dims"]])) for t in hdr["tensors"] if is_gemma4_decoder_linear(t["name"])}
    got = sorted(k[:-2] for k in pack if k.endswith(".q"))
    if set(got) != set(want) or set(k[:-2] for k in pack if k.endswith(".d")) != set(want):
        miss, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        raise SystemExit(f"EXPORT ABORTADO: el pack no cubre los {len(want)} lineales del original (faltan {len(miss)}: {miss[:3]}; sobran {len(extra)}: {extra[:3]})")
    for n, shp in want.items():
        if tuple(pack[n + ".q"].shape) != shp or tuple(pack[n + ".d"].shape) != (shp[0], shp[1] // GROUP):
            raise SystemExit(f"EXPORT ABORTADO: forma del pack para {n}: {pack[n + '.q'].shape} != {shp}")
    if meta.get("format") != "gemma4-klqat-pack-v1" or meta.get("group") != str(GROUP) or meta.get("grid") != "fp16":
        raise SystemExit(f"EXPORT ABORTADO: metadatos del pack inesperados: {meta}")
    return got


def export_rotated_gguf(eff: dict[str, np.ndarray], original: Path, out: Path, seed: int, block: int | None, tmpdir: Path,
                        expected_signs_sha: str | None = None, expected_block: int | None = None) -> dict:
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
    if expected_signs_sha is not None:       # la base del GGUF escrito DEBE ser la del entrenamiento: si no, los pesos quedarian en otra base y el modelo seria basura
        got = signs_sha256(read_signs(Path(out)), read_block(Path(out)))      # bloque y signos leidos del GGUF ESCRITO, no de lo que se pidio
        if got != expected_signs_sha:
            Path(out).unlink(missing_ok=True)
            raise SystemExit(f"EXPORT ABORTADO: la base rotada del GGUF escrito (seed={seed}, bloque) no es la del entrenamiento ({got[:12]} != {expected_signs_sha[:12]}). Usa la misma --seed/--block-size con la que se roto el warm start.")
    return info


def export_rotated_gguf_streaming(pack: dict[str, np.ndarray], names: list[str], original: Path, out: Path, seed: int, block: int | None, tmpdir: Path,
                                  expected_signs_sha: str | None = None) -> tuple[dict, dict]:
    """Igual que `pack_effective` + `leak_check` + `export_rotated_gguf`, pero UN tensor cada vez y con los temporales en FP16.

    Motivo: en el portatil (RAM 16 GiB, 10-16 GiB libres en disco) el camino clasico necesita ~7,4 GiB de RAM (los 205 efectivos en fp32) y ~7,4 GiB de .npy fp32 a la vez
    ademas del F16 de salida (8,6 GiB). Los efectivos son q*d con d en la rejilla fp16, es decir EXACTOS en fp16, asi que el .npy se guarda en fp16 (3,7 GiB) tras comprobarlo
    tensor a tensor; `apply_hadamard_gguf` hace `np.load(...).astype(np.float32)`, de modo que el GGUF resultante es bit a bit el mismo. La comprobacion de cero fugas
    (el port numpy de `quantize_row_pq2_0_ref` sobre TODOS los grupos) se hace tambien tensor a tensor. Devuelve (info de apply_hadamard, resumen de fugas)."""
    from apply_hadamard_gemma4 import apply_hadamard_gguf
    tmpdir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    tot = {"tensors": 0, "groups": 0, "groups_with_leak": 0, "max_abs_roundtrip_diff": 0.0, "bad_tensors": [], "zero_leak": True}
    for n in names:
        eff = pack_effective(pack, [n])[n]                              # fp32 [out, in], un solo tensor (<= ~75 MiB)
        chk = leak_check({n: eff})                                      # asserta tambien que es exacto en fp16
        tot["tensors"] += 1
        tot["groups"] += chk["groups"]
        tot["groups_with_leak"] += chk["groups_with_leak"]
        tot["max_abs_roundtrip_diff"] = max(tot["max_abs_roundtrip_diff"], chk["max_abs_roundtrip_diff"])
        if not chk["zero_leak"]:
            tot["bad_tensors"].append(n)
            tot["zero_leak"] = False
        w16 = eff.astype(np.float16)
        if not np.array_equal(w16.astype(np.float32), eff):
            raise SystemExit(f"EXPORT ABORTADO: {n}: el efectivo no es exacto en fp16 (la escala no esta en la rejilla fp16)")
        q = tmpdir / (n.replace(".", "_") + ".npy")
        np.save(q, w16)
        paths[n] = q
    if not tot["zero_leak"]:
        raise SystemExit(f"EXPORT ABORTADO: el pack tiene grupos que PQ2_0 no reproduce: {tot}")
    info = apply_hadamard_gguf(Path(original), Path(out), "hadamard", block, seed, False, None, replace_rot=paths)
    for q in paths.values():
        q.unlink(missing_ok=True)
    if expected_signs_sha is not None:
        got = signs_sha256(read_signs(Path(out)), read_block(Path(out)))
        if got != expected_signs_sha:
            Path(out).unlink(missing_ok=True)
            raise SystemExit(f"EXPORT ABORTADO: la base rotada del GGUF escrito (seed={seed}, bloque) no es la del entrenamiento ({got[:12]} != {expected_signs_sha[:12]}).")
    return info, tot


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, required=True, help="pack_*.safetensors del entrenamiento (name.q / name.d)")
    ap.add_argument("--original", type=Path, required=True, help="GGUF F16 ORIGINAL (sin rotar) del que salio el estudiante")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42, help="la MISMA semilla (signos) con la que se roto el warm start")
    ap.add_argument("--block-size", type=int, default=None)
    ap.add_argument("--report", type=Path, default=None)
    a = ap.parse_args()
    pack, meta = load_pack(a.pack)
    if "signs_sha256" not in meta:
        raise SystemExit("EXPORT ABORTADO: el pack no lleva metadatos de la base rotada (signs_sha256/block): no se puede garantizar que coincida con el entrenamiento")
    names = check_pack_matches_original(pack, meta, a.original)
    info, chk = export_rotated_gguf_streaming(pack, names, a.original, a.out, a.seed, a.block_size, a.out.parent / ".gemma4_export_tmp",
                                              expected_signs_sha=meta["signs_sha256"])
    rep = {"leak_self_check": chk, "hadamard": {k: info.get(k) for k in ("mode", "block_size", "version", "sign_mode", "rotated_tensors")}, "out": a.out.name,
           "next": "python b3_2_gemma4_edge/pq2_guard.py quantize -i <out> -o <PQ2_0.gguf>  (205 PQ2_0 + protegidos en Q6_K, auditado)"}
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
