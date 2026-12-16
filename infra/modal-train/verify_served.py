#!/usr/bin/env python
"""Verificación bit a bit: checkpoint servido (formato oficial, /vol/served/...) frente al original publicado (/vol/hf, revisión fijada).

Comprueba, sin cargar los pesos en RAM (lee rangos de bytes de los safetensors):
  1. Biyección exacta 1:1 de claves: official_name(original) == servido, sin claves de más ni de menos (incluye los I64 de la PLE).
  2. Por tensor: mismo dtype, misma shape, mismo número de bytes y mismo sha256 de los bytes.
  3. Metadatos I64 de la PLE: vocab_sizes = 16 primos >= base, offsets acumulados, tabla [padded_rows, 128] con padded múltiplo de 512.
  4. config.json servido: text_config con los mismos valores que el original (salvo model_type/architectures) y language_model_only.
Escribe $JOB_DIR/verify_served.json y sale con rc!=0 si algo falla.

  python verify_served.py --original <snapshot> --served <dir> [--base 74000]
  python verify_served.py --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

CHUNK = 64 << 20


def official_name(k: str) -> str:
    if k == "lm_head.weight" or k.startswith("model.language_model."):
        return k
    if k.startswith("model."):
        return "model.language_model." + k[len("model."):]
    raise ValueError(f"tensor inesperado: {k}")


def header(f: Path) -> tuple[dict, int]:
    with open(f, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        return json.loads(fh.read(n)), 8 + n


def index(d: Path) -> dict[str, tuple[Path, dict, int]]:
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        h, base = header(f)
        for k, v in h.items():
            if k != "__metadata__":
                if k in out:
                    raise SystemExit(f"clave duplicada {k}")
                out[k] = (f, v, base)
    return out


def sha_of(f: Path, base: int, off: list[int]) -> tuple[str, int]:
    h, n = hashlib.sha256(), off[1] - off[0]
    with open(f, "rb") as fh:
        fh.seek(base + off[0])
        left = n
        while left:
            b = fh.read(min(CHUNK, left))
            if not b:
                raise IOError(f"{f}: fin de fichero inesperado")
            h.update(b)
            left -= len(b)
    return h.hexdigest(), n


def read_i64(f: Path, base: int, meta: dict) -> list[int]:
    a, b = meta["data_offsets"]
    with open(f, "rb") as fh:
        fh.seek(base + a)
        raw = fh.read(b - a)
    return [int.from_bytes(raw[i:i + 8], "little", signed=True) for i in range(0, len(raw), 8)]


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def head_layout(base: int, n: int = 16) -> tuple[list[int], list[int], int]:
    sizes, offs, acc, p = [], [], 0, base - 1
    for _ in range(n):
        p += 1
        while not is_prime(p):
            p += 1
        sizes.append(p)
        offs.append(acc)
        acc += p
    return sizes, offs, acc


def verify(orig: Path, served: Path, base: int) -> dict:
    o, s = index(orig), index(served)
    mapped = {official_name(k): k for k in o}
    res = {"original": str(orig), "served": str(served), "n_original": len(o), "n_served": len(s),
           "injective": len(mapped) == len(o), "missing_in_served": sorted(set(mapped) - set(s))[:20],
           "extra_in_served": sorted(set(s) - set(mapped))[:20], "mismatches": [], "bytes_compared": 0, "dtypes": {}}
    res["bijection"] = res["injective"] and not res["missing_in_served"] and not res["extra_in_served"] and len(o) == len(s)
    for sk, ok in sorted(mapped.items()):
        if sk not in s:
            continue
        (fo, mo, bo), (fs, ms, bs) = o[ok], s[sk]
        problems = []
        if mo["dtype"] != ms["dtype"]:
            problems.append(f"dtype {mo['dtype']} != {ms['dtype']}")
        if mo["shape"] != ms["shape"]:
            problems.append(f"shape {mo['shape']} != {ms['shape']}")
        ho, no = sha_of(fo, bo, mo["data_offsets"])
        hs, ns = sha_of(fs, bs, ms["data_offsets"])
        if no != ns or ho != hs:
            problems.append(f"bytes {no}/{ns} sha {ho[:12]}/{hs[:12]}")
        res["bytes_compared"] += no
        res["dtypes"][ms["dtype"]] = res["dtypes"].get(ms["dtype"], 0) + 1
        if problems:
            res["mismatches"].append({"key": sk, "problems": problems})
    # PLE I64
    pre = next(k[: -len("ngram_heads_vocab_sizes")] for k in s if k.endswith("ple_embedding.ngram_heads_vocab_sizes"))
    vs = read_i64(s[pre + "ngram_heads_vocab_sizes"][0], s[pre + "ngram_heads_vocab_sizes"][2], s[pre + "ngram_heads_vocab_sizes"][1])
    of = read_i64(s[pre + "ngram_heads_offsets"][0], s[pre + "ngram_heads_offsets"][2], s[pre + "ngram_heads_offsets"][1])
    lm = s[pre + "layer_multipliers"][1]
    tab = s[pre + "ngram_embedding.shard_0.weight"][1]
    sizes, offs, tot = head_layout(base)
    padded = -(-tot // 512) * 512
    res["ple"] = {"prefix": pre, "vocab_sizes_ok": vs == sizes, "offsets_ok": of == offs,
                  "table_shape": tab["shape"], "table_dtype": tab["dtype"], "table_ok": tab["shape"] == [padded, 128],
                  "layer_multipliers": {"dtype": lm["dtype"], "shape": lm["shape"]},
                  "i64_dtypes_ok": all(s[pre + k][1]["dtype"] == "I64" for k in
                                       ("ngram_heads_vocab_sizes", "ngram_heads_offsets", "layer_multipliers")),
                  "expected": {"base": base, "raw_rows": tot, "padded_rows": padded}}
    # config
    co = json.loads((orig / "config.json").read_text(encoding="utf-8"))
    cs = json.loads((served / "config.json").read_text(encoding="utf-8"))
    tc = cs.get("text_config", {})
    diff = {k: (v, tc.get(k)) for k, v in co.items() if k not in ("architectures", "model_type", "transformers_version", "auto_map")
            and tc.get(k) != v}
    res["config"] = {"served_model_type": cs.get("model_type"), "served_architectures": cs.get("architectures"),
                     "language_model_only": cs.get("language_model_only"), "text_config_diffs": diff}
    res["served_file_sha256"] = {}
    for f in sorted(served.iterdir()):
        if f.is_file():
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for b in iter(lambda: fh.read(CHUNK), b""):
                    h.update(b)
            res["served_file_sha256"][f.name] = h.hexdigest()
    res["pass"] = (res["bijection"] and not res["mismatches"] and all(
        res["ple"][k] for k in ("vocab_sizes_ok", "offsets_ok", "table_ok", "i64_dtypes_ok"))
        and not diff and cs.get("language_model_only") is True)
    return res


def selftest() -> int:
    import struct
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "o").mkdir(); (t / "s").mkdir()
        sizes, offs, tot = head_layout(101)
        pad = -(-tot // 512) * 512

        def write(d: Path, names: dict[str, tuple[str, list[int], bytes]]):
            hdr, body, off = {}, b"", 0
            for k, (dt, sh, raw) in names.items():
                hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(raw)]}
                body += raw; off += len(raw)
            hb = json.dumps(hdr).encode()
            (d / "model-00001-of-00001.safetensors").write_bytes(len(hb).to_bytes(8, "little") + hb + body)
        p = "model.layers.1.ple.ple_embedding."
        t_o = {"model.embed_tokens.weight": ("BF16", [2, 2], b"\x01" * 8), "lm_head.weight": ("BF16", [2, 2], b"\x02" * 8),
               p + "ngram_heads_vocab_sizes": ("I64", [16], b"".join(struct.pack("<q", x) for x in sizes)),
               p + "ngram_heads_offsets": ("I64", [16], b"".join(struct.pack("<q", x) for x in offs)),
               p + "layer_multipliers": ("I64", [2], b"\x00" * 16),
               p + "ngram_embedding.shard_0.weight": ("BF16", [pad, 128], b"\x00" * 0)}
        t_o[p + "ngram_embedding.shard_0.weight"] = ("BF16", [pad, 128], b"\x03" * (pad * 128 * 2))
        write(t / "o", t_o)
        write(t / "s", {official_name(k): v for k, v in t_o.items()})
        cfg = {"num_experts": 4, "model_type": "qwen4_moe_text"}
        (t / "o" / "config.json").write_text(json.dumps(cfg))
        (t / "s" / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "language_model_only": True,
                                                         "text_config": {"num_experts": 4, "model_type": "qwen4_moe_text"}}))
        ok = verify(t / "o", t / "s", 101)["pass"]
        t_bad = dict(t_o); t_bad["lm_head.weight"] = ("BF16", [2, 2], b"\x09" * 8)
        write(t / "s", {official_name(k): v for k, v in t_bad.items()})
        bad = verify(t / "o", t / "s", 101)
        ok &= not bad["pass"] and bad["mismatches"][0]["key"] == "lm_head.weight"
    print("SELFTEST-VERIFY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--original", type=Path)
    ap.add_argument("--served", type=Path)
    ap.add_argument("--base", type=int, default=74000)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    res = verify(a.original, a.served, a.base)
    out = Path(os.environ.get("JOB_DIR", ".")) / "verify_served.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("pass", "bijection", "n_original", "n_served", "bytes_compared", "dtypes", "ple")}))
    return 0 if res["pass"] else 4


if __name__ == "__main__":
    sys.exit(main())
