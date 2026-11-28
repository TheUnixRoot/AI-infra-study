#!/usr/bin/env python3
"""Fase 0: Inspect Gemma 4 E2B & E4B (BF16 & QAT) GGUF headers remotely or locally."""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import urllib.request
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

GGUF_MAGIC = b"GGUF"
U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
_FIXED_FMT = {
    U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
    F32: "<f", BOOL: "<?", U64: "<Q", I64: "<q", F64: "<d",
}
_FIXED_SZ = {k: struct.calcsize(v) for k, v in _FIXED_FMT.items()}

# ggml_type sizes: (block_size, type_size_bytes) from ggml.c
GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 19: "IQ2_XXS", 20: "IQ2_XS", 30: "BF16",
    34: "TQ1_0", 35: "TQ2_0", 141: "Q2_0", 142: "PQ2_0", 143: "PTQ1_0", 144: "PQ1_0",
}
GGML_GEOM: dict[int, tuple[int, int]] = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
    14: (256, 210), 30: (1, 2), 34: (256, 54), 35: (256, 66),
    141: (64, 18), 142: (128, 34), 143: (128, 28), 144: (64, 10),
}


class RemoteRangeStream:
    """Seekable HTTP Range reader fetching only requested header chunks."""

    def __init__(self, url: str, chunk_bytes: int = 4 * 1024 * 1024) -> None:
        self.url = url
        self.chunk_bytes = chunk_bytes
        self.pos = 0
        self.cache: dict[int, bytes] = {}
        self.bytes_fetched = 0

    def _fetch_chunk(self, cid: int) -> bytes:
        if cid in self.cache:
            return self.cache[cid]
        start = cid * self.chunk_bytes
        end = start + self.chunk_bytes - 1
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={start}-{end}", "User-Agent": "ai-infra-study/1.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        self.cache[cid] = data
        self.bytes_fetched += len(data)
        return data

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> None:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            raise ValueError("Unsupported whence")

    def read(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            cid = self.pos // self.chunk_bytes
            off = self.pos % self.chunk_bytes
            chunk = self._fetch_chunk(cid)
            if off >= len(chunk):
                break
            take = min(n - len(out), len(chunk) - off)
            out.extend(chunk[off : off + take])
            self.pos += take
        return bytes(out)


def _read_str(f) -> bytes:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)


def _skip_kv_val(f, t: int, key: str) -> object:
    keep_full = (
        not key.startswith("tokenizer.ggml.")
        or key in ("tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id")
    )
    if t == STR:
        raw = _read_str(f)
        return raw.decode("utf-8", "replace") if keep_full or key == "tokenizer.chat_template" else f"<str len={len(raw)}>"
    if t == ARR:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == STR:
            if key == "tokenizer.ggml.tokens":
                toks = []
                for _ in range(n):
                    toks.append(_read_str(f))
                return toks
            for _ in range(n):
                slen = struct.unpack("<Q", f.read(8))[0]
                f.seek(slen, 1)
            return f"<arr[str] len={n}>"
        sz = _FIXED_SZ[et]
        if key == "tokenizer.ggml.token_type" or n > 64:
            f.seek(sz * n, 1)
            return f"<arr[{et}] len={n}>"
        raw = f.read(sz * n)
        return list(struct.unpack("<" + _FIXED_FMT[et][1:] * n, raw))
    return struct.unpack(_FIXED_FMT[t], f.read(_FIXED_SZ[t]))[0]


def parse_gguf_anatomy(f) -> dict[str, object]:
    magic = f.read(4)
    if magic != GGUF_MAGIC:
        raise ValueError(f"Not a GGUF stream (magic={magic!r})")
    version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

    meta: dict[str, object] = {}
    tokens: list[bytes] = []
    for _ in range(n_kv):
        k = _read_str(f).decode("utf-8", "replace")
        t = struct.unpack("<I", f.read(4))[0]
        v = _skip_kv_val(f, t, k)
        if k == "tokenizer.ggml.tokens":
            tokens = v  # type: ignore[assignment]
            meta[k] = f"<arr[str] len={len(tokens)}>"
        else:
            meta[k] = v

    tensors = []
    for _ in range(n_tensors):
        name = _read_str(f).decode("utf-8", "replace")
        nd = struct.unpack("<I", f.read(4))[0]
        dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
        ttype = struct.unpack("<I", f.read(4))[0]
        offset = struct.unpack("<Q", f.read(8))[0]
        tensors.append({"name": name, "dims": dims, "type": ttype, "type_name": GGML_TYPE_NAMES.get(ttype, str(ttype)), "offset": offset})

    return {"version": version, "n_tensors": n_tensors, "n_kv": n_kv, "meta": meta, "tokens": tokens, "tensors": tensors}


DECODER_LINEAR_SUFFIXES = (
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight",
    "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
)


def classify_tensor(name: str) -> str:
    if name.startswith("mm.") or name.startswith("v.") or name.startswith("a.") or "vision" in name or "audio" in name:
        return "EXCLUDED_MULTIMODAL"
    if name in ("token_embd.weight", "output.weight", "per_layer_token_embd.weight", "per_layer_model_proj.weight"):
        return "PROTECTED_TEXT"
    if name.startswith("blk."):
        parts = name.split(".", 2)
        if len(parts) == 3:
            suf = parts[2]
            if suf in DECODER_LINEAR_SUFFIXES:
                return "DECODER_LINEAR"
            if suf in ("inp_gate.weight", "proj.weight"):
                return "PROTECTED_TEXT"
    return "CONTINUOUS_F32"


def estimate_mib(nelem: int, gtype_name: str, ncols: int) -> float:
    name_to_id = {v: k for k, v in GGML_TYPE_NAMES.items()}
    tid = name_to_id[gtype_name]
    bs, bsz = GGML_GEOM[tid]
    if ncols % bs != 0:
        # Matches llama-quantize tensor_type_fallback
        if gtype_name in ("PQ2_0", "Q2_0", "TQ1_0", "TQ2_0"):
            tid = 2 if ncols % 32 == 0 else 1  # Q4_0 else F16
        elif gtype_name == "Q6_K":
            tid = 8 if ncols % 32 == 0 else 1  # Q8_0 else F16
        bs, bsz = GGML_GEOM[tid]
    return (nelem / bs) * bsz / (1024 ** 2)


def analyze_spec(label: str, repo: str, fname: str, local_path: Path | None) -> dict[str, object]:
    fetched_mib = 0.0
    if local_path is not None and local_path.is_file():
        with local_path.open("rb") as fp:
            parsed = parse_gguf_anatomy(fp)
    else:
        url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
        rs = RemoteRangeStream(url)
        parsed = parse_gguf_anatomy(rs)
        fetched_mib = round(rs.bytes_fetched / (1024 ** 2), 2)

    meta: dict[str, object] = parsed["meta"]  # type: ignore[assignment]
    tokens: list[bytes] = parsed["tokens"]  # type: ignore[assignment]
    tensors: list[dict[str, object]] = parsed["tensors"]  # type: ignore[assignment]

    tok_idx = {}
    for candidate in (b"<bos>", b"<eos>", b"<start_of_turn>", b"<end_of_turn>", b"<|turn>", b"<turn|>", b"<|thought|>", b"<thought>", b"</thought>", b"<|think|>", b"<|/think|>"):
        if candidate in tokens:
            tok_idx[candidate.decode("utf-8", "replace")] = tokens.index(candidate)

    buckets: dict[str, list[dict[str, object]]] = {
        "DECODER_LINEAR": [],
        "PROTECTED_TEXT": [],
        "EXCLUDED_MULTIMODAL": [],
        "CONTINUOUS_F32": [],
    }
    raw_mib_by_bucket: Counter[str] = Counter()
    in_dims: Counter[int] = Counter()
    out_dims: Counter[int] = Counter()
    suffix_shapes: dict[str, set[tuple[int, ...]]] = {}
    q_dims: Counter[int] = Counter()
    has_output_weight = False
    fallback_128_tensors: list[str] = []

    for t in tensors:
        name = str(t["name"])
        dims: list[int] = t["dims"]  # type: ignore[assignment]
        nelem = int(math.prod(dims))
        tname = str(t["type_name"])
        raw_mib = estimate_mib(nelem, tname, int(dims[0]))
        b = classify_tensor(name)
        t["bucket"] = b
        t["raw_mib"] = round(raw_mib, 3)
        buckets[b].append(t)
        raw_mib_by_bucket[b] += raw_mib

        if name == "output.weight":
            has_output_weight = True
        if b == "DECODER_LINEAR":
            ncols = int(dims[0])
            in_dims[ncols] += 1
            out_dims[int(dims[1])] += 1
            if ncols % 128 != 0:
                fallback_128_tensors.append(f"{name}:{dims}")
            suf = name.split(".", 2)[2]
            suffix_shapes.setdefault(suf, set()).add(tuple(dims))
        if name.startswith("blk."):
            q_dims[t["type_name"]] += 1

    # Largest power of 2 dividing EVERY DECODER_LINEAR ncols
    if in_dims:
        g = 0
        for d in in_dims:
            g = math.gcd(g, d)
        max_pow2 = g & -g
        preferred_block = 512 if max_pow2 >= 512 else (256 if max_pow2 >= 256 else max_pow2)
    else:
        max_pow2 = 0
        preferred_block = 0

    def project_size(decoder_fmt: str, embd_fmt: str, ple_tok_fmt: str, ple_gate_fmt: str) -> dict[str, object]:
        tot = {"DECODER_LINEAR": 0.0, "PROTECTED_TEXT": 0.0, "CONTINUOUS_F32": 0.0, "EXCLUDED_MULTIMODAL": 0.0}
        host_lazy_mib = 0.0
        embd_mib = 0.0
        ple_proj_gate_mib = 0.0
        for b, lst in buckets.items():
            for t in lst:
                name = str(t["name"])
                dims = t["dims"]
                nelem = int(math.prod(dims))
                ncols = int(dims[0])
                if b == "DECODER_LINEAR":
                    tot[b] += estimate_mib(nelem, decoder_fmt, ncols)
                elif b == "PROTECTED_TEXT":
                    if name == "per_layer_model_proj.weight":
                        orig = str(t["type_name"])
                        m = estimate_mib(nelem, orig if orig in GGML_GEOM else "BF16", ncols)
                        tot[b] += m
                        ple_proj_gate_mib += m
                    elif name == "per_layer_token_embd.weight":
                        m = estimate_mib(nelem, ple_tok_fmt, ncols)
                        tot[b] += m
                        host_lazy_mib += m
                    elif name in ("token_embd.weight", "output.weight"):
                        m = estimate_mib(nelem, embd_fmt, ncols)
                        tot[b] += m
                        embd_mib += m
                    else:
                        m = estimate_mib(nelem, ple_gate_fmt, ncols)
                        tot[b] += m
                        ple_proj_gate_mib += m
                else:
                    orig = str(t["type_name"])
                    tot[b] += estimate_mib(nelem, orig if orig in GGML_GEOM else "F32", ncols)
        out_d: dict[str, object] = {k: round(v, 1) for k, v in tot.items()}
        total_mib = round(sum(tot.values()), 1)
        gpu_vram_mib = round(total_mib - host_lazy_mib, 1)
        out_d["TOTAL_MIB"] = total_mib
        out_d["HOST_LAZY_PLE_MIB"] = round(host_lazy_mib, 1)
        out_d["GPU_VRAM_WEIGHTS_MIB"] = gpu_vram_mib
        out_d["GPU_BREAKDOWN"] = {
            "decoder_linear_mib": round(tot["DECODER_LINEAR"], 1),
            "token_embd_tied_mib": round(embd_mib, 1),
            "ple_proj_and_gates_mib": round(ple_proj_gate_mib, 1),
            "continuous_f32_mib": round(tot["CONTINUOUS_F32"], 1),
        }
        out_d["FITS_GTX1050_2048MIB_WITH_KV"] = gpu_vram_mib <= 1650.0
        return out_d

    budgets = {
        "source_raw_mib": {k: round(v, 1) for k, v in raw_mib_by_bucket.items()} | {"TOTAL_MIB": round(sum(raw_mib_by_bucket.values()), 1)},
        "pq2_embd_q6k_ple_q6k": project_size("PQ2_0", "Q6_K", "Q6_K", "Q6_K"),
        "pq2_embd_q6k_ple_q8_0": project_size("PQ2_0", "Q6_K", "Q8_0", "Q6_K"),
        "pq2_embd_q4_0_ple_q6k": project_size("PQ2_0", "Q4_0", "Q6_K", "Q4_0"),
        "pq2_embd_q4_0_ple_q4_0": project_size("PQ2_0", "Q4_0", "Q4_0", "Q4_0"),
        "pq2_compact_embd_pq2_ple_q6k": project_size("PQ2_0", "PQ2_0", "Q6_K", "Q6_K"),
        "pq2_compact_embd_pq2_ple_q4_0": project_size("PQ2_0", "PQ2_0", "Q4_0", "Q4_0"),
    }

    arch = str(meta.get("general.architecture", ""))
    relevant_meta = {
        k: v for k, v in meta.items()
        if k.startswith("general.") or k.startswith(f"{arch}.") or k == "tokenizer.chat_template" or k.startswith("tokenizer.ggml.")
    }

    return {
        "label": label,
        "repo": repo,
        "filename": fname,
        "remote_header_fetched_mib": fetched_mib,
        "n_tensors": len(tensors),
        "tensor_types_count": dict(Counter(str(t["type_name"]) for t in tensors)),
        "bucket_counts": {k: len(v) for k, v in buckets.items()},
        "tied_output": not has_output_weight,
        "decoder_linear_in_dims": {str(k): v for k, v in sorted(in_dims.items())},
        "decoder_linear_suffix_shapes": {k: [list(s) for s in sorted(v)] for k, v in sorted(suffix_shapes.items())},
        "non_divisible_128_decoder_tensors": fallback_128_tensors,
        "max_hadamard_pow2_divisor": max_pow2,
        "recommended_hadamard_block_size": preferred_block,
        "special_tokens_found": tok_idx,
        "chat_template_preview": str(meta.get("tokenizer.chat_template", ""))[:1200],
        "arch_hparams": {k: v for k, v in relevant_meta.items() if k != "tokenizer.chat_template" and not k.startswith("tokenizer.ggml.")},
        "protected_text_tensors": [{"name": t["name"], "dims": t["dims"], "type": t["type_name"], "raw_mib": t["raw_mib"]} for t in buckets["PROTECTED_TEXT"]],
        "mib_budgets": budgets,
    }


DEFAULT_TARGETS = [
    ("gemma4_e2b_bf16", "ggml-org/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-BF16.gguf"),
    ("gemma4_e2b_qat_f16", "prithivMLmods/gemma-4-E2B-it-qat-GGUF", "gemma-4-E2B-it-qat.F16.gguf"),
    ("gemma4_e2b_qat_q4_0_google", "google/gemma-4-E2B-it-qat-q4_0-gguf", "gemma-4-E2B_q4_0-it.gguf"),
    ("gemma4_e4b_bf16", "ggml-org/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-BF16.gguf"),
    ("gemma4_e4b_qat_f16", "prithivMLmods/gemma-4-E4B-it-qat-GGUF", "gemma-4-E4B-it-qat.F16.gguf"),
    ("gemma4_e4b_qat_q4_0_google", "google/gemma-4-E4B-it-qat-q4_0-gguf", "gemma-4-E4B_q4_0-it.gguf"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Gemma 4 E2B & E4B GGUF anatomy (local or remote HF range)")
    parser.add_argument("--model-tag", choices=("all", "gemma4_e2b", "gemma4_e4b"), default="all")
    parser.add_argument("--source-type", choices=("all", "bf16", "qat"), default="all")
    parser.add_argument("--local", type=Path, default=None, help="Optional single local GGUF path to inspect")
    args = parser.parse_args()

    results = {}
    if args.local is not None:
        results[args.local.stem] = analyze_spec(args.local.stem, "local", args.local.name, args.local)
    else:
        for label, repo, fname in DEFAULT_TARGETS:
            if args.model_tag != "all" and args.model_tag not in label:
                continue
            if args.source_type == "bf16" and "bf16" not in label:
                continue
            if args.source_type == "qat" and "qat" not in label:
                continue
            local_cand = SCRIPT_DIR / "models" / fname
            res = analyze_spec(label, repo, fname, local_cand if local_cand.is_file() else None)
            results[label] = res
            b = res["mib_budgets"]
            print(
                f"[{label}] tensors={res['n_tensors']} tied={res['tied_output']} hadamard_B={res['recommended_hadamard_block_size']} | "
                f"GPU_VRAM(Q6K={b['pq2_embd_q6k_ple_q6k']['GPU_VRAM_WEIGHTS_MIB']} MiB, "
                f"Q4_0={b['pq2_embd_q4_0_ple_q6k']['GPU_VRAM_WEIGHTS_MIB']} MiB, "
                f"Compact={b['pq2_compact_embd_pq2_ple_q6k']['GPU_VRAM_WEIGHTS_MIB']} MiB) | "
                f"HOST_PLE(Q6K={b['pq2_embd_q6k_ple_q6k']['HOST_LAZY_PLE_MIB']} MiB)",
                flush=True,
            )

    out_path = SCRIPT_DIR / "gemma4_anatomy.json"
    out_path.write_text(json.dumps({"models": results}, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
