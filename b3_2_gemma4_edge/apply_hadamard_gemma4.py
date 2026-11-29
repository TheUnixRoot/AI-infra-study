#!/usr/bin/env python3
"""Apply PrismML Sylvester-Hadamard + diagonal sign rotation to Gemma 4 F16/BF16 GGUF.

Generates an identity-equivalent F16/BF16 GGUF carrying the `prism.hadamard.*` KV contract
verified against `PrismML-Eng/llama.cpp` (`src/llama-model.cpp` `LLM_ARCH_GEMMA4`).

By default (`--rotate-embd` omitted):
  - Folds ONLY `DECODER_LINEAR` weights (`attn_{q,k,v,output}` and `ffn_{gate,up,down}`)
  - Leaves `token_embd.weight` unrotated (`prism.hadamard.version = 1`, `tied_output = false`)
  - Protects `token_embd.weight` and `per_layer_*` (`per_layer_token_embd`, `inp_gate`, `proj`)
    from Hadamard/ternary distortion.

With `--rotate-embd` (for COMPACT ablation):
  - Also folds `token_embd.weight` and sets `prism.hadamard.version = 2`, `tied_output = true`,
    `prism.hadamard.inverse_weight_names = ["token_embd.weight"]`.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np

from gguf_io import (
    ARR,
    BOOL,
    FLOAT_ITEMSIZE,
    GGML_TYPE_NAMES,
    GGUF_MAGIC,
    I32,
    STR,
    U32,
    enc_kv_val,
    enc_str,
    encode_float_tensor_bytes,
    fold_hadamard_f32,
    is_gemma4_decoder_linear,
    kv_as_dict,
    read_float_tensor_f32,
    read_gguf_header,
    sylvester_hadamard,
)


def detect_max_pow2_divisor(dims: list[int]) -> int:
    common = 0
    for d in dims:
        common = math.gcd(common, int(d))
    return common & -common if common > 0 else 1


def apply_hadamard_gguf(
    input_path: Path,
    output_path: Path,
    mode: str,
    block_size: int | None,
    seed: int,
    rotate_embd: bool,
    manifest_out: Path | None = None,
    replace_rot: dict[str, Path] | None = None,
) -> dict:
    """`replace_rot` maps tensor name -> .npy of values ALREADY in the rotated space (GPTQ output), written as-is."""
    replace_rot = replace_rot or {}
    t0 = time.monotonic()
    hdr = read_gguf_header(input_path)
    kv_dict = kv_as_dict(hdr)
    arch = kv_dict.get("general.architecture")
    if arch != "gemma4":
        raise RuntimeError(f"Expected general.architecture='gemma4', got {arch!r}")

    tensors = hdr["tensors"]
    alignment = hdr["alignment"]
    data_start = hdr["data_start"]

    has_output = any(t["name"] == "output.weight" for t in tensors)
    if rotate_embd and has_output:
        raise RuntimeError(
            "prism.hadamard.tied_output=True requires output.weight to be absent from GGUF"
        )

    weight_names = sorted(t["name"] for t in tensors if is_gemma4_decoder_linear(t["name"]))
    if not weight_names:
        raise RuntimeError(f"No Gemma 4 DECODER_LINEAR weights found in {input_path}")

    fold_set = set(weight_names)
    if rotate_embd:
        if not any(t["name"] == "token_embd.weight" for t in tensors):
            raise RuntimeError("token_embd.weight not found for --rotate-embd")
        fold_set.add("token_embd.weight")

    for t in tensors:
        if t["name"] in fold_set and int(t["type"]) not in FLOAT_ITEMSIZE:
            tname = GGML_TYPE_NAMES.get(int(t["type"]), str(t["type"]))
            raise RuntimeError(
                f"Tensor {t['name']} has non-float type {tname}; Hadamard folding requires F32/F16/BF16."
            )

    widths = sorted({int(t["dims"][0]) for t in tensors if t["name"] in fold_set})
    max_pow2 = detect_max_pow2_divisor(widths)
    if mode == "identity":
        effective_block = 1
        sign_mode = "identity"
    else:
        effective_block = min(512, max_pow2) if block_size is None else int(block_size)
        if effective_block <= 0 or (effective_block & (effective_block - 1)) != 0:
            raise ValueError(f"block_size must be a power of 2, got {effective_block}")
        for w in widths:
            if w % effective_block != 0:
                raise ValueError(
                    f"Decoder input dim {w} is not divisible by block_size={effective_block}"
                )
        sign_mode = "explicit"

    signs_by_width: dict[int, np.ndarray] = {}
    if mode == "hadamard":
        rng = np.random.default_rng(seed)
        for w in widths:
            signs_by_width[w] = rng.choice(
                np.array([-1, 1], dtype=np.int32), size=w
            ).astype(np.float32)

    H = sylvester_hadamard(effective_block)
    if mode == "hadamard":
        ident_err = float(np.max(np.abs(H @ H - np.eye(effective_block, dtype=np.float32))))
        assert ident_err < 1e-5, f"Hadamard orthogonality failed: {ident_err}"

    out_kv = [
        (k, t, v)
        for (k, t, v) in hdr["kv"]
        if not (k == "prism" or k.startswith("prism.") or k.startswith("split."))
    ]

    version = 2 if rotate_embd else 1
    out_kv.extend(
        [
            ("prism.hadamard.tied_output", BOOL, bool(rotate_embd)),
            ("prism.hadamard.version", U32, version),
            ("prism.hadamard.block_size", U32, effective_block),
            ("prism.hadamard.transform", STR, b"normalized-sylvester-walsh-hadamard"),
            ("prism.hadamard.axis", STR, b"input-last-dimension"),
            ("prism.hadamard.sign_mode", STR, sign_mode.encode("ascii")),
            ("prism.hadamard.weight_names", ARR, (STR, [n.encode("utf-8") for n in weight_names])),
        ]
    )
    if sign_mode == "explicit":
        flat_signs: list[int] = []
        for w in widths:
            flat_signs.extend(int(x) for x in signs_by_width[w].astype(np.int32).tolist())
        out_kv.append(("prism.hadamard.sign_widths", ARR, (I32, [int(w) for w in widths])))
        out_kv.append(("prism.hadamard.sign_values", ARR, (I32, flat_signs)))
    if rotate_embd:
        out_kv.append(("prism.hadamard.inverse_weight_names", ARR, (STR, [b"token_embd.weight"])))

    kv_blob = b"".join(
        enc_str(k) + struct.pack("<I", t) + enc_kv_val(t, v) for (k, t, v) in out_kv
    )

    # Compute exact tensor byte sizes from source file offsets so even non-float pass-through works
    by_offset = sorted(tensors, key=lambda x: int(x["offset"]))
    file_end = input_path.stat().st_size
    size_by_name: dict[str, int] = {}
    for idx, t in enumerate(by_offset):
        ttype = int(t["type"])
        if ttype in FLOAT_ITEMSIZE:
            nbytes = int(math.prod(t["dims"])) * FLOAT_ITEMSIZE[ttype]
        else:
            next_off = int(by_offset[idx + 1]["offset"]) if idx + 1 < len(by_offset) else (file_end - data_start)
            nbytes = next_off - int(t["offset"])
        size_by_name[t["name"]] = nbytes

    ti_chunks = []
    rel_off = 0
    for t in tensors:
        nbytes = size_by_name[t["name"]]
        t["nbytes"] = nbytes
        t["out_offset"] = rel_off
        ti_chunks.append(enc_str(t["name"]))
        ti_chunks.append(struct.pack("<I", len(t["dims"])))
        ti_chunks.append(struct.pack(f"<{len(t['dims'])}Q", *t["dims"]))
        ti_chunks.append(struct.pack("<IQ", int(t["type"]), rel_off))
        rel_off += ((nbytes + alignment - 1) // alignment) * alignment
    ti_blob = b"".join(ti_chunks)

    head_blob = struct.pack("<4sIQQ", GGUF_MAGIC, hdr["version"], len(tensors), len(out_kv))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(".gguf.tmp")
    if tmp_out.exists():
        tmp_out.unlink()

    rotated = 0
    max_orth_err = 0.0
    with input_path.open("rb") as fin, tmp_out.open("wb") as fout:
        fout.write(head_blob)
        fout.write(kv_blob)
        fout.write(ti_blob)
        cur_pos = fout.tell()
        pad0 = (-cur_pos) % alignment
        if pad0:
            fout.write(b"\x00" * pad0)

        for t in tensors:
            nbytes = int(t["nbytes"])
            if t["name"] in replace_rot:
                arr = np.load(replace_rot[t["name"]]).astype(np.float32)
                assert list(arr.shape) == list(reversed(t["dims"])), (t["name"], arr.shape, t["dims"])
                raw = encode_float_tensor_bytes(arr, int(t["type"]))
                assert len(raw) == nbytes, f"Encoded byte count mismatch for {t['name']}: {len(raw)} != {nbytes}"
                fout.write(raw)
                rotated += 1
            elif mode == "hadamard" and t["name"] in fold_set:
                w_f32 = read_float_tensor_f32(fin, data_start, t)
                in_dim = int(t["dims"][0])
                w_rot = fold_hadamard_f32(w_f32, signs_by_width[in_dim], H)
                if rotated < 3:
                    # Quick round-trip orthogonality spot-check: (W_rot @ H.T) * signs ~= W_f32
                    w_back = fold_hadamard_f32(w_rot, None, H.T) * signs_by_width[in_dim][None, :]
                    err = float(np.max(np.abs(w_back - w_f32)))
                    max_orth_err = max(max_orth_err, err)
                raw = encode_float_tensor_bytes(w_rot, int(t["type"]))
                assert len(raw) == nbytes, f"Encoded byte count mismatch for {t['name']}: {len(raw)} != {nbytes}"
                fout.write(raw)
                rotated += 1
            else:
                fin.seek(data_start + int(t["offset"]))
                remaining = nbytes
                while remaining > 0:
                    chunk = fin.read(min(remaining, 32 * 1024 * 1024))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading tensor {t['name']}")
                    fout.write(chunk)
                    remaining -= len(chunk)

            tpad = (-nbytes) % alignment
            if tpad:
                fout.write(b"\x00" * tpad)

    if output_path.exists():
        output_path.unlink()
    tmp_out.replace(output_path)

    dt = time.monotonic() - t0
    mib = output_path.stat().st_size / (1024 ** 2)
    info = {
        "input_name": input_path.name,
        "output_name": output_path.name,
        "architecture": arch,
        "mode": mode,
        "block_size": effective_block,
        "seed": seed,
        "sign_mode": sign_mode,
        "rotate_embd": bool(rotate_embd),
        "version": version,
        "n_weight_names": len(weight_names),
        "n_rotated_tensors": rotated,
        "sign_widths": widths,
        "spot_roundtrip_max_abs_err": max_orth_err,
        "output_mib": round(mib, 2),
        "elapsed_sec": round(dt, 2),
    }
    print(
        f"[ok] mode={mode} block_size={effective_block} version={version} rotate_embd={rotate_embd} "
        f"weight_names={len(weight_names)} rotated={rotated} -> {output_path.name} "
        f"({mib:.1f} MiB in {dt:.1f}s)"
    )
    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, required=True, help="Input F16/BF16 Gemma 4 GGUF")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output Hadamard GGUF")
    parser.add_argument(
        "--mode",
        choices=("hadamard", "identity"),
        default="hadamard",
        help="hadamard = rotated B=512 (default); identity = unrotated block_size=1 baseline",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="Hadamard block size (default: auto max pow2 divisor <= 512)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--rotate-embd",
        action="store_true",
        help="Also fold token_embd.weight and set tied_output=true, version=2",
    )
    parser.add_argument("--manifest-out", type=Path, default=None)
    args = parser.parse_args()

    apply_hadamard_gguf(
        input_path=args.input,
        output_path=args.output,
        mode=args.mode,
        block_size=args.block_size,
        seed=args.seed,
        rotate_embd=args.rotate_embd,
        manifest_out=args.manifest_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
