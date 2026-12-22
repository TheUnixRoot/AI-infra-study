#!/usr/bin/env python3
"""Corpus de healing de Exp002: ids del vocabulario RECORTADO del brazo B, en filas de 2048 tokens (formato de heal_lib.ShardedRows).

Fuentes: Wikipedia 20231101 (en, es, fr, de, zh), un fragmento parquet por idioma, y CodeSearchNet (go, java). Se excluyen por texto
exacto los documentos usados en vocabfit/vocabheld/calib/eval; la evaluación (heldout) sale de la partición `eval` y se comprueba que
ninguna ventana de 32 tokens suya aparece en el entrenamiento.

    python build_data.py --tokenizer tokenizer_98304.json --corpus DIR --cache DIR --out DIR --tokens 150000000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "b3_6_prelude_prune_n3a1" / "scripts"))

ROW = 2048
ROWS_PER_SHARD = 4096
SHARE = {"en": 0.35, "code": 0.20, "es": 0.15, "fr": 0.10, "de": 0.10, "zh": 0.10}
WIKI = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.{lang}/train-00001-of-{n:05d}.parquet"
CSN = "https://huggingface.co/datasets/code-search-net/code_search_net/resolve/main/{lang}/train-00000-of-00001.parquet"
SOURCES = {"en": [WIKI.format(lang="en", n=41)], "es": [WIKI.format(lang="es", n=13)], "fr": [WIKI.format(lang="fr", n=17)],
           "de": [WIKI.format(lang="de", n=20)], "zh": [WIKI.format(lang="zh", n=6)],
           "code": [CSN.format(lang="go"), CSN.format(lang="java")]}
EXCLUDE_PARTS = ("vocabfit", "vocabheld", "calib", "eval")


def digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def excluded(corpus: Path) -> set[bytes]:
    out = set()
    for part in EXCLUDE_PARTS:
        for f in corpus.glob(f"*_{part}.jsonl"):
            with open(f, encoding="utf-8") as fh:
                out.update(digest(json.loads(x)) for x in fh)
    return out


def download(url: str, dst: Path) -> Path:
    if dst.exists():
        return dst
    tmp = dst.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            f.write(b)
    tmp.replace(dst)
    return dst


def docs(path: Path, column: str, batch: int = 512):
    import pyarrow.parquet as pq
    for rb in pq.ParquetFile(path).iter_batches(batch_size=batch, columns=[column]):
        yield rb.column(0).to_pylist()


class Writer:
    def __init__(self, out: Path):
        self.out, self.rows, self.shards, self.buf = out, [], [], []

    def add(self, row: np.ndarray):
        self.rows.append(row)
        if len(self.rows) == ROWS_PER_SHARD:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        name = f"shard_{len(self.shards):03d}.npy"
        np.save(self.out / name, np.stack(self.rows).astype(np.uint32))
        self.shards.append({"name": name, "rows": len(self.rows)})
        self.rows = []


def main() -> int:
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=150_000_000)
    ap.add_argument("--eval-len", type=int, default=512)
    ap.add_argument("--eval-rows", type=int, default=3)
    a = ap.parse_args()
    out, cache = Path(a.out), Path(a.cache)
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "heldout").mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(a.tokenizer)
    eos = tok.token_to_id("<eos>")
    skip = excluded(Path(a.corpus))
    print(f"documentos excluidos (texto exacto): {len(skip)}", flush=True)

    # heldout: filas de la particion eval, repartidas
    held, domains = [], []
    for lang in SHARE:
        with open(Path(a.corpus) / f"{lang}_eval.jsonl", encoding="utf-8") as fh:
            ids = []
            for e in tok.encode_batch([json.loads(x) for x in fh], add_special_tokens=False):
                ids += e.ids + [eos]
        n = len(ids) // a.eval_len
        for i in range(a.eval_rows):
            c = int(i * n / a.eval_rows)
            held.append(ids[c * a.eval_len:(c + 1) * a.eval_len])
            domains.append(lang)
    held = np.array(held, dtype=np.uint32)
    np.save(out / "heldout" / "heldout_ids.npy", held)
    (out / "heldout" / "heldout_meta.json").write_text(json.dumps({"domain_of_row": domains}), encoding="utf-8")

    writer = Writer(out / "train")
    report = {}
    for lang, share in SHARE.items():
        quota = int(a.tokens * share)
        got, ndocs, buf = 0, 0, []
        column = "func_code_string" if lang == "code" else "text"
        for url in SOURCES[lang]:
            if got >= quota:
                break
            path = download(url, cache / f"{lang}_{url.rsplit('/', 2)[-2]}.parquet")
            for batch in docs(path, column):
                batch = [t for t in batch if t and digest(t) not in skip]
                for e in tok.encode_batch(batch, add_special_tokens=False):
                    buf += e.ids
                    buf.append(eos)
                    ndocs += 1
                    while len(buf) >= ROW and got < quota:
                        writer.add(np.array(buf[:ROW], dtype=np.uint32))
                        buf = buf[ROW:]
                        got += ROW
                if got >= quota:
                    break
            path.unlink()                                            # datos de terceros: se borran tras tokenizar
        report[lang] = {"tokens": got, "docs": ndocs, "cuota": quota}
        print(lang, report[lang], flush=True)
    writer.flush()
    total = sum(v["tokens"] for v in report.values())
    manifest = {"row_len": ROW, "shards": writer.shards, "tokens": total, "by_lang": report, "vocab": tok.get_vocab_size(), "eos": eos,
                "sources": SOURCES, "tokenizer_sha256": hashlib.sha256(Path(a.tokenizer).read_bytes()).hexdigest()}
    (out / "train" / "train_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    # verificacion: ventanas de 32 tokens del heldout dentro del entrenamiento
    from heal_data import rolling_hashes
    ref = np.unique(np.concatenate([rolling_hashes(r.astype(np.int64), 32) for r in held]))
    hits = 0
    for s in writer.shards:
        arr = np.load(out / "train" / s["name"]).astype(np.int64)
        for row in arr:
            h = rolling_hashes(row, 32)
            pos = np.searchsorted(ref, h).clip(max=len(ref) - 1)
            hits += int((ref[pos] == h).sum())
    ver = {"ventanas_de_32_del_heldout": int(len(ref)), "coincidencias_en_train": hits, "tokens_train": total, "max_id": int(max(
        np.load(out / "train" / s["name"]).max() for s in writer.shards)), "vocab": tok.get_vocab_size()}
    (out / "data_verification.json").write_text(json.dumps(ver, indent=1), encoding="utf-8")
    print(json.dumps(ver))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
