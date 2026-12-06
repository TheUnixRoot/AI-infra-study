"""HTTP-Range + safetensors-header helpers for stream_surgery_bf16.py (no disk caches outside .tmp)."""
from __future__ import annotations

import json
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TMP = ROOT / ".tmp"
for _k in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TMP", "TEMP", "TMPDIR"):
    os.environ[_k] = str(TMP / "hf_cache") if _k.startswith(("HF", "HUGGING")) else str(TMP)
sys.path.insert(0, str(HERE))

from extract_ple_bf16 import _fetch_range_chunk, _make_session  # noqa: E402

REPO = "Qwen/Qwen4-35B-A3B"
SPAN = 16 * 1024 * 1024
HDR_CACHE = TMP / "all_shard_headers.json"
HLEN_CACHE = TMP / "shard_hdrlen.json"
SRC_LAYER_PREFIX = "model.language_model.layers.{l}."


def load_headers() -> dict[str, dict]:
    return json.loads(HDR_CACHE.read_text())["headers"]


def flat_index(headers: dict[str, dict]) -> dict[str, tuple[str, dict]]:
    out = {}
    for sf, hh in headers.items():
        for n, v in hh.items():
            if n != "__metadata__":
                out[n] = (sf, v)
    return out


def hdr_len(shard: str) -> int:
    cache = json.loads(HLEN_CACHE.read_text()) if HLEN_CACHE.is_file() else {}
    if shard not in cache:
        box = [_make_session()]
        raw, _ = _fetch_range_chunk(box, f"https://huggingface.co/{REPO}/resolve/main/{shard}", 0, 7, 8, -1, 0)
        cache[shard] = 8 + struct.unpack("<Q", raw)[0]
        HLEN_CACHE.write_text(json.dumps(cache))
    return int(cache[shard])


def fetch_abs(shard: str, a: int, b: int) -> bytes:
    """Absolute byte range [a, b) of a source shard, returned in memory (<=16MiB spans, 3 threads)."""
    url = f"https://huggingface.co/{REPO}/resolve/main/{shard}"
    spans = [(s, min(s + SPAN, b)) for s in range(a, b, SPAN)]
    buf = bytearray(b - a)

    def one(sp):
        box = [_make_session()]
        data, _ = _fetch_range_chunk(box, url, sp[0], sp[1] - 1, sp[1] - sp[0], -1, sp[0])
        buf[sp[0] - a: sp[1] - a] = data

    with ThreadPoolExecutor(3) as ex:
        list(ex.map(one, spans))
    return bytes(buf)


def tensor_abs(flat: dict, name: str) -> tuple[str, int, int]:
    sf, v = flat[name]
    base = hdr_len(sf)
    return sf, base + v["data_offsets"][0], base + v["data_offsets"][1]


def fetch_tensor_bytes(flat: dict, name: str) -> bytes:
    sf, a, b = tensor_abs(flat, name)
    return fetch_abs(sf, a, b)


def layer_tensor_names(flat: dict, l: int) -> list[str]:
    pre = SRC_LAYER_PREFIX.format(l=l)
    names = []
    for n in flat:
        if not n.startswith(pre):
            continue
        if "ngram_embedding.shard_" in n:
            continue
        if n.endswith(("ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_offsets",
                       "ple_embedding.ngram_heads_vocab_sizes")):
            continue
        assert flat[n][1]["dtype"] == "BF16", (n, flat[n][1]["dtype"])
        names.append(n)
    return sorted(names)


def download_layer(flat: dict, l: int, dest: Path) -> dict:
    """Batched Range download of ONLY layer l BF16 tensors into dest (one raw .bin per tensor)."""
    man_p = dest / "manifest.json"
    if man_p.is_file() and json.loads(man_p.read_text()).get("complete"):
        return json.loads(man_p.read_text())
    dest.mkdir(parents=True, exist_ok=True)
    pre = SRC_LAYER_PREFIX.format(l=l)
    names = layer_tensor_names(flat, l)
    items = []
    for i, n in enumerate(names):
        sf, a, b = tensor_abs(flat, n)
        f = dest / f"t{i:03d}.bin"
        with open(f, "wb") as fh:
            fh.truncate(b - a)
        items.append({"name": n, "rel": n[len(pre):], "shard": sf, "a": a, "b": b, "file": f.name,
                      "shape": flat[n][1]["shape"]})
    items.sort(key=lambda t: (t["shard"], t["a"]))
    # contiguous runs per shard, cut into <=16MiB spans
    runs: list[list[dict]] = []
    for it in items:
        if runs and runs[-1][-1]["shard"] == it["shard"] and runs[-1][-1]["b"] == it["a"]:
            runs[-1].append(it)
        else:
            runs.append([it])
    jobs = []
    for run in runs:
        ra, rb = run[0]["a"], run[-1]["b"]
        for s in range(ra, rb, SPAN):
            jobs.append((run, run[0]["shard"], s, min(s + SPAN, rb)))

    def do(job):
        run, sf, s, e = job
        box = [_make_session()]
        data, _ = _fetch_range_chunk(box, f"https://huggingface.co/{REPO}/resolve/main/{sf}", s, e - 1, e - s, -1, s)
        for it in run:
            lo, hi = max(s, it["a"]), min(e, it["b"])
            if lo < hi:
                with open(dest / it["file"], "r+b") as fh:
                    fh.seek(lo - it["a"])
                    fh.write(data[lo - s: hi - s])

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(do, jobs))
    for it in items:
        assert (dest / it["file"]).stat().st_size == it["b"] - it["a"], it["name"]
    man = {"layer": l, "complete": True, "tensors": {it["rel"]: {"file": it["file"], "shape": it["shape"],
           "bytes": it["b"] - it["a"]} for it in items}}
    man_p.write_text(json.dumps(man))
    return man


def read_raw_bf16(path: Path, shape):
    import torch
    arr = np.fromfile(path, dtype=np.uint16)
    return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16).reshape(shape)


def memmap_u16(path: Path, shape):
    return np.memmap(path, dtype=np.uint16, mode="r", shape=tuple(shape))
