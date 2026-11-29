#!/usr/bin/env python3
"""Shared GGUF v3 streaming I/O and Sylvester-Hadamard helpers for Gemma 4 edge experiments."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

GGUF_MAGIC = b"GGUF"

# GGUF v3 metadata value types
U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)

_FIXED_FMT = {
    U8: "<B",
    I8: "<b",
    U16: "<H",
    I16: "<h",
    U32: "<I",
    I32: "<i",
    F32: "<f",
    BOOL: "<?",
    U64: "<Q",
    I64: "<q",
    F64: "<d",
}
_FIXED_SZ = {k: struct.calcsize(v) for k, v in _FIXED_FMT.items()}

# GGML tensor type IDs (verified against bin-prism / llama.h)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30
# Tensor type ids (ggml.h of prism-src). Note: llama-quantize ftype PQ2_0 is 141, but the tensor type is 142.
GGML_TYPE_PQ2_0 = 142
GGML_TYPE_PTQ1_0 = 143
GGML_TYPE_PQ1_0 = 144

GGML_TYPE_NAMES: dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q4_0: "Q4_0",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_Q6_K: "Q6_K",
    GGML_TYPE_BF16: "BF16",
    GGML_TYPE_PQ1_0: "PQ1_0",
    GGML_TYPE_PTQ1_0: "PTQ1_0",
    GGML_TYPE_PQ2_0: "PQ2_0",
}

FLOAT_ITEMSIZE: dict[int, int] = {
    GGML_TYPE_F32: 4,
    GGML_TYPE_F16: 2,
    GGML_TYPE_BF16: 2,
}

DECODER_LINEAR_SUFFIXES: tuple[str, ...] = (
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_qkv.weight",
    "attn_output.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
)


def is_gemma4_decoder_linear(name: str) -> bool:
    """Return True iff tensor is a Gemma 4 foldable/ternarizable decoder projection."""
    if not name.startswith("blk."):
        return False
    parts = name.split(".", 2)
    return len(parts) == 3 and parts[1].isdigit() and parts[2] in DECODER_LINEAR_SUFFIXES


def _read_bytes_str(f) -> bytes:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)


def _read_kv_val(f, t: int) -> Any:
    if t == STR:
        return _read_bytes_str(f)
    if t == ARR:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == STR:
            return (et, [_read_bytes_str(f) for _ in range(n)])
        sz = _FIXED_SZ[et]
        return (et, f.read(sz * n))
    return struct.unpack(_FIXED_FMT[t], f.read(_FIXED_SZ[t]))[0]


def read_gguf_header(path: Path) -> dict[str, Any]:
    """Read GGUF header, KV metadata entries, and tensor table quickly."""
    with path.open("rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file")
        version = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]

        kv: list[tuple[str, int, Any]] = []
        for _ in range(n_kv):
            k = _read_bytes_str(f).decode("utf-8", "replace")
            t = struct.unpack("<I", f.read(4))[0]
            v = _read_kv_val(f, t)
            kv.append((k, t, v))

        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_bytes_str(f).decode("utf-8", "replace")
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ttype = struct.unpack("<I", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            tensors.append({"name": name, "dims": dims, "type": ttype, "offset": offset})

        header_end = f.tell()

    alignment = 32
    for k, _, v in kv:
        if k == "general.alignment":
            alignment = int(v)
    pad = (-header_end) % alignment
    data_start = header_end + pad
    return {
        "version": version,
        "kv": kv,
        "tensors": tensors,
        "alignment": alignment,
        "data_start": data_start,
    }


def kv_as_dict(hdr: dict[str, Any]) -> dict[str, Any]:
    """Convert GGUF KV tuples into a Python dictionary with decoded STR values."""
    out: dict[str, Any] = {}
    for k, t, v in hdr["kv"]:
        if t == STR and isinstance(v, (bytes, bytearray)):
            out[k] = bytes(v).decode("utf-8", "replace")
        else:
            out[k] = v
    return out


def enc_str(b: bytes | str) -> bytes:
    raw = b.encode("utf-8") if isinstance(b, str) else b
    return struct.pack("<Q", len(raw)) + raw


def enc_kv_val(t: int, v: Any) -> bytes:
    if t == STR:
        return enc_str(v)
    if t == ARR:
        et, items = v
        if et == STR:
            parts = [struct.pack("<IQ", et, len(items))]
            parts.extend(enc_str(it) for it in items)
            return b"".join(parts)
        if isinstance(items, (bytes, bytearray)):
            n = len(items) // _FIXED_SZ[et]
            return struct.pack("<IQ", et, n) + bytes(items)
        n = len(items)
        return struct.pack("<IQ", et, n) + struct.pack("<" + _FIXED_FMT[et][1:] * n, *items)
    return struct.pack(_FIXED_FMT[t], v)


def read_float_tensor_f32(fin, data_start: int, tensor: dict[str, Any]) -> np.ndarray:
    """Read an F32, F16, or BF16 tensor into row-major float32 shape tuple(reversed(dims))."""
    ttype = int(tensor["type"])
    count = int(math.prod(tensor["dims"]))
    shape = tuple(reversed(tensor["dims"]))
    fin.seek(data_start + int(tensor["offset"]))
    if ttype == GGML_TYPE_F32:
        arr = np.fromfile(fin, dtype=np.dtype("<f4"), count=count).reshape(shape)
        return arr.astype(np.float32, copy=False)
    if ttype == GGML_TYPE_F16:
        arr = np.fromfile(fin, dtype=np.dtype("<f2"), count=count).reshape(shape)
        return arr.astype(np.float32)
    if ttype == GGML_TYPE_BF16:
        u16 = np.fromfile(fin, dtype=np.dtype("<u2"), count=count).reshape(shape)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return f32
    raise TypeError(f"Unsupported float tensor type {ttype} for {tensor['name']}")


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> BF16 stored as little-endian uint16."""
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    u32 = x32.view(np.uint32)
    rounding_bias = ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    return np.where(nan_mask, np.uint16(0x7FC0), rounded).astype("<u2", copy=False)


def encode_float_tensor_bytes(arr_f32: np.ndarray, ttype: int) -> bytes:
    """Encode float32 array into raw GGUF bytes matching F32, F16, or BF16."""
    if ttype == GGML_TYPE_F32:
        return np.ascontiguousarray(arr_f32, dtype="<f4").tobytes(order="C")
    if ttype == GGML_TYPE_F16:
        return np.ascontiguousarray(arr_f32, dtype="<f2").tobytes(order="C")
    if ttype == GGML_TYPE_BF16:
        return np.ascontiguousarray(f32_to_bf16_u16(arr_f32)).tobytes(order="C")
    raise TypeError(f"Cannot encode float tensor type {ttype}")


def sylvester_hadamard(block_size: int) -> np.ndarray:
    """Normalized Sylvester-Walsh-Hadamard matrix matching Prism llama-model.cpp."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {block_size}")
    if block_size == 1:
        return np.ones((1, 1), dtype=np.float32)

    idx = np.arange(block_size, dtype=np.uint32)
    and_mat = idx[:, None] & idx[None, :]
    if hasattr(np, "bitwise_count"):
        parity = np.bitwise_count(and_mat) & 1
    else:
        parity = np.zeros_like(and_mat, dtype=np.uint32)
        for b in range(block_size.bit_length()):
            parity ^= (and_mat >> b) & 1
    scale = np.float32(1.0 / math.sqrt(float(block_size)))
    return np.where(parity, -scale, scale).astype(np.float32)


def fold_hadamard_f32(weight_f32: np.ndarray, signs: np.ndarray | None, H: np.ndarray) -> np.ndarray:
    """Fold W_f = (W * D) @ H along the last (input) dimension in bounded RAM."""
    block_size = int(H.shape[0])
    w = np.array(weight_f32, dtype=np.float32, copy=True)
    if signs is not None:
        if w.shape[-1] != signs.shape[0]:
            raise ValueError(f"Weight input dim {w.shape[-1]} != signs len {signs.shape[0]}")
        w *= signs[None, :]

    if block_size > 1:
        if w.shape[-1] % block_size != 0:
            raise ValueError(f"Input dim {w.shape[-1]} not divisible by block_size {block_size}")
        lead_shape = w.shape[:-1]
        n_blocks = w.shape[-1] // block_size
        w_blk = w.reshape(-1, block_size)
        chunk_rows = 32768
        out = np.empty_like(w_blk)
        for start in range(0, w_blk.shape[0], chunk_rows):
            end = min(start + chunk_rows, w_blk.shape[0])
            out[start:end] = w_blk[start:end] @ H
        w = out.reshape(*lead_shape, n_blocks * block_size)
    return w


def read_gguf_tensor_raw_f32(path: Path, hdr: dict[str, Any], name: str) -> np.ndarray:
    """Convenience single-tensor loader returning row-major float32."""
    by_name = {t["name"]: t for t in hdr["tensors"]}
    if name not in by_name:
        raise KeyError(f"Tensor {name!r} not found in {path}")
    with path.open("rb") as fin:
        return read_float_tensor_f32(fin, hdr["data_start"], by_name[name])
