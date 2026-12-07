#!/usr/bin/env python
"""Mini-split FUERA DE DISTRIBUCION (OOD) para comparar v2 y v3 del healing: 24 chunks de 256 tokens, 0 EUR.

  EN   : WikiText-2 raw *test*, SOLO articulos que no son los 10 del held-out original, con los artefactos de WikiText (` @-@ `, ` , `...) limpiados
  ES   : Wikipedia en espanol (wikimedia/wikipedia 20231101.es, parquet por rangos), articulos generales al azar
  code : Python de la biblioteca estandar de CPython 3.11 (licencia PSF), distinta de codeparrot/CodeFeedback del corpus de healing

Deduplicacion contra `data_heal/` por TOKENS: ningun chunk comparte una ventana de 32 tokens con `train_ids.npy` (23,9 M tokens) ni con los 16
chunks held-out (criterio de `heal_n1_data.py --verify`); las coincidencias de 16 tokens se informan. Salida: artifacts/ood/ood_ids.npy + ood_meta.json
(solo ids y procedencia, sin texto). Nunca imprime ni guarda HF_TOKEN.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_calib_corpus as BC  # noqa: E402  (fija HF_HOME/TMP en .tmp)
import build_eval_heldout as B  # noqa: E402
import heal_n1_data as D  # noqa: E402

import numpy as np  # noqa: E402

ROOT = BC.ROOT
OUT = ROOT / "artifacts" / "ood"
SEQ, PER = 256, 8
HELDOUT_ARTICLES = {28, 6, 52, 11, 27, 34, 54, 35, 38, 37}   # de artifacts/eval_*_meta.json
STDLIB = ["argparse", "collections/__init__", "json/decoder", "json/encoder", "textwrap", "statistics", "heapq", "fractions", "bisect",
          "shlex", "csv", "string", "queue", "sched", "pprint", "tempfile", "contextlib", "functools", "dataclasses", "enum"]


def clean_wikitext(t: str) -> str:
    t = t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    t = re.sub(r" ([,.;:!?%)\]])", r"\1", t)
    t = re.sub(r"([(\[$]) ", r"\1", t)
    t = t.replace(" 's", "'s").replace(" n't", "n't").replace(" 're", "'re").replace(" 've", "'ve").replace(" 'd", "'d").replace(" 'll", "'ll")
    t = re.sub(r"\n = [^\n]*= \n", "\n", t)
    return re.sub(r"\n{2,}", "\n", t).strip()


def windows(tok_ids: list[int], rng: random.Random, tries: int = 12):
    n = len(tok_ids)
    for _ in range(tries):
        if n < SEQ + 200:
            return
        s = rng.randint(100, n - SEQ - 1)
        yield tok_ids[s:s + SEQ]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tok = BC.load_tokenizer()
    rng = random.Random(20261207)
    train = np.load(ROOT / "data_heal" / "train_ids.npy", mmap_mode="r")
    held = np.load(ROOT / "data_heal" / "heldout_ids.npy").astype(np.int32)

    # referencia de ventanas de 32 y 16 tokens (corpus de healing + held-out)
    def ref_hashes(n):
        flat = np.asarray(train).reshape(-1)
        hs = [D.rolling_hashes(flat[s:s + 4_000_000 + n - 1], n) for s in range(0, len(flat), 4_000_000)]
        hs += [D.rolling_hashes(r, n) for r in held]
        return np.unique(np.concatenate(hs))
    R32, R16 = ref_hashes(32), ref_hashes(16)
    print(f"ventanas de referencia: 32-tok {len(R32):,} | 16-tok {len(R16):,}", flush=True)

    def hits(ids, R, n):
        return int(np.isin(D.rolling_hashes(np.asarray(ids), n), R).sum())

    chunks, meta = [], []

    def take(domain, source, docs):
        got = 0
        for src, text in docs:
            if got >= PER:
                break
            ids = BC.encode(tok, text)
            for w in windows(ids, rng):
                if hits(w, R32, 32) == 0:
                    chunks.append(w)
                    meta.append({"domain": domain, "source": src, "hits16": hits(w, R16, 16)})
                    got += 1
                    break
        print(f"  {domain}: {got}/{PER} chunks", flush=True)
        assert got == PER, f"fuente insuficiente para {domain}"

    # EN: WikiText-2 test, articulos distintos de los del held-out
    arts = [(s, a) for s, a in B.wikitext_docs() if int(s.rsplit("article", 1)[1]) not in HELDOUT_ARTICLES]
    rng.shuffle(arts)
    take("en", "wikitext-2-raw-v1/test", [(s, clean_wikitext(a)) for s, a in arts])

    # ES: Wikipedia ES por parquet
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    fs = HfFileSystem()
    files = sorted(fs.glob("datasets/wikimedia/wikipedia/20231101.es/*.parquet"))
    es_docs = []
    for _ in range(6):
        path = rng.choice(files)
        pf = pq.ParquetFile(fs.open(path, "rb"))
        g = rng.randrange(pf.metadata.num_row_groups)
        rows = pf.read_row_group(g, columns=["title", "text"]).to_pylist()
        rng.shuffle(rows)
        es_docs += [(f"wikimedia/wikipedia[20231101.es]#{r['title']}", r["text"]) for r in rows if 3500 <= len(r["text"]) <= 20000]
        if len(es_docs) >= 60:
            break
    take("es", "wikimedia/wikipedia 20231101.es", es_docs)

    # code: stdlib de CPython
    lib = Path(sys.base_prefix) / "Lib"
    py = []
    for m in STDLIB:
        f = lib / f"{m}.py"
        if f.is_file():
            t = f.read_text(encoding="utf-8", errors="replace")
            py.append((f"cpython-stdlib/{m}.py", t[800:]))
    rng.shuffle(py)
    take("code", "cpython stdlib (PSF)", py)

    arr = np.asarray(chunks, dtype=np.int32)
    assert arr.shape == (3 * PER, SEQ), arr.shape
    np.save(OUT / "ood_ids.npy", arr)
    rep = {"seq": SEQ, "per_domain": PER, "domains": [m["domain"] for m in meta], "chunks": meta, "python": sys.version.split()[0],
           "dedup": {"vs": "data_heal/train_ids.npy (23.9 M tokens) + 16 held-out chunks", "token_32gram_hits": int(sum(hits(c, R32, 32) for c in chunks)),
                     "token_16gram_hits": int(sum(m["hits16"] for m in meta))},
           "sha256": hashlib.sha256(arr.tobytes()).hexdigest()}
    (OUT / "ood_meta.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("dedup", "sha256")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
