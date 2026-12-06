#!/usr/bin/env python
"""Held-out eval split for the Qwen4 surgery (EN / ES technical / code / <think>), deduplicated against the calibration corpora.

Outputs (b3_4_qwen4_9b_surgery/artifacts/):
  eval_35b_heldout_ids.npy   int32 [domains*per_domain, seq]  exact token ids (domain-major: en, es, code, think)
  eval_heldout_meta.json     per-chunk domain/source/contamination + decoded text (relative sources only)

Sources: WikiText-2 raw *test* (EN), repo docs/code NOT present in router_calib.txt / ple_freq_corpus.txt (ES technical, code),
         real <think> traces of open-r1/OpenR1-Math-220k (via datasets-server rows API, offsets far from any calibration use).
Dedup: word 8-gram overlap against data/router_calib.txt + data/ple_freq_corpus.txt; a chunk is accepted only if < MAX_OVERLAP.
Never prints/stores HF_TOKEN. Caches stay under .tmp (D:).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_calib_corpus as BC  # noqa: E402  (sets HF_HOME/TMP env inside .tmp)

import numpy as np  # noqa: E402

ROOT, REPO, DATA = BC.ROOT, BC.REPO, BC.DATA
ART = ROOT / "artifacts"
MAX_OVERLAP = 0.02
DOMAINS = ["en", "es", "code", "think"]


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def gram_set(text: str, n: int = 8) -> set[int]:
    w = words(text)
    return {int.from_bytes(hashlib.blake2b(" ".join(w[i:i + n]).encode(), digest_size=8).digest(), "little")
            for i in range(max(0, len(w) - n + 1))}


def overlap(text: str, ref: set[int]) -> float:
    g = gram_set(text)
    return (len(g & ref) / len(g)) if g else 1.0


def exact_chunk(tok, ids: list[int], start: int, seq: int):
    n = seq
    for _ in range(8):
        window = ids[start:start + n]
        if len(window) < seq - 8:
            return None
        text = tok.decode(window)
        if "�" in text or BC.SEP in text:
            return None
        ids2 = BC.encode(tok, text)
        if len(ids2) == seq:
            return text, ids2
        n += seq - len(ids2)
    return None


def take(tok, docs, count, seq, rng, ref, label, min_tokens=None, aligned_first=False):
    """docs: list[(source, text)]. Draw `count` exact-seq chunks from distinct docs with overlap < MAX_OVERLAP."""
    got, seen = [], set()
    order = list(range(len(docs)))
    rng.shuffle(order)
    tried = 0
    for i in order:
        if len(got) >= count:
            break
        src, text = docs[i]
        ids = BC.encode(tok, text)
        if len(ids) < (min_tokens or seq * 2):
            continue
        for _ in range(8):
            tried += 1
            s = 0 if (aligned_first and not got) else rng.randint(0, len(ids) - seq - 16)
            r = exact_chunk(tok, ids, s, seq)
            if not r or r[0] in seen:
                continue
            ov = overlap(r[0], ref)
            if ov < MAX_OVERLAP:
                seen.add(r[0])
                got.append({"domain": label, "source": src, "overlap": round(ov, 4), "text": r[0], "ids": r[1]})
                break
    print(f"[{label}] chunks={len(got)}/{count} windows_tried={tried}", flush=True)
    return got


def wikitext_docs():
    import pandas as pd
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    lines = pd.read_parquet(p)["text"].tolist()
    arts, cur = [], []
    for ln in lines:
        if re.match(r"^ = [^=].* = \n?$", ln) and cur:
            arts.append("".join(cur)); cur = []
        cur.append(ln)
    arts.append("".join(cur))
    return [(f"wikitext-2-raw-v1/test#article{i}", a) for i, a in enumerate(arts) if len(a) > 3000]


def repo_docs(domain: str):
    ext_doc = {".md", ".typ", ".txt", ".rst"}
    ext_code = {".py", ".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp", ".c", ".sh"}
    out = []
    for p in BC.iter_files(REPO):
        if p.suffix.lower() not in (ext_doc if domain == "es" else ext_code):
            continue
        rel = str(p.relative_to(REPO)).replace("\\", "/")
        # NOTE: all first-party repo code/docs are already inside the calibration corpora (dedup rejects them); the only
        # unseen code is third-party llama.cpp Python (bin-qwen4/conversion, MIT), kept and disclosed in the meta/report.
        if "/.build" in rel or "/bin-prism" in "/" + rel:
            continue
        t = BC.read_text(p, limit=10**9)  # whole file: dedup decides what survives
        if not t:
            continue
        lang = BC.lang_of(t)
        if (domain == "es" and lang == "es") or (domain == "code" and lang == "code"):
            out.append((str(p.relative_to(REPO)).replace("\\", "/"), t))
    return out


ESWIKI_QUERIES = ["memoria caché del procesador", "microprocesador arquitectura", "aprendizaje automático red neuronal",
                  "sistema de archivos", "compilador lenguaje de programación", "sistema operativo núcleo"]


def eswiki_docs():
    import time
    import requests
    hdr = {}
    if os.environ.get("HF_TOKEN", "").strip():
        hdr["Authorization"] = "Bearer " + os.environ["HF_TOKEN"].strip()
    docs, seen = [], set()
    for q in ESWIKI_QUERIES:
        for attempt in range(6):
            r = requests.get("https://datasets-server.huggingface.co/search", headers=hdr, timeout=90,
                             params={"dataset": "wikimedia/wikipedia", "config": "20231101.es", "split": "train",
                                     "query": q, "offset": 0, "length": 8})
            if r.status_code == 503:  # index still loading
                time.sleep(20)
                continue
            r.raise_for_status()
            break
        else:
            continue
        for row in r.json()["rows"]:
            ro = row["row"]
            if ro["title"] in seen or len(ro["text"]) < 3500 or BC.lang_of(ro["text"]) != "es":
                continue
            seen.add(ro["title"])
            docs.append((f"wikimedia/wikipedia[20231101.es]#{ro['title']}", ro["text"]))
    print("candidate ES-wiki articles:", len(docs), flush=True)
    return docs


def think_docs(tok, n_rows: int, offsets: list[int]):
    import requests
    hdr = {}
    if os.environ.get("HF_TOKEN", "").strip():
        hdr["Authorization"] = "Bearer " + os.environ["HF_TOKEN"].strip()
    docs = []
    for off in offsets:
        r = requests.get("https://datasets-server.huggingface.co/rows", headers=hdr, timeout=90,
                         params={"dataset": "open-r1/OpenR1-Math-220k", "config": "default", "split": "train",
                                 "offset": off, "length": n_rows})
        r.raise_for_status()
        for row in r.json()["rows"]:
            ro = row["row"]
            gens = ro.get("generations") or []
            if not gens or not gens[0].lstrip().startswith("<think>"):
                continue
            prompt = tok.apply_chat_template([{"role": "user", "content": ro["problem"]}], tokenize=False,
                                             add_generation_prompt=True)
            trace = gens[0].lstrip()
            if prompt.rstrip().endswith("<think>"):
                trace = trace[len("<think>"):]
            docs.append((f"open-r1/OpenR1-Math-220k#row{ro.get('uuid', off)}", prompt + trace))
    return docs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--per-domain", type=int, default=2)
    ap.add_argument("--seed", type=int, default=4321)
    ap.add_argument("--out-ids", type=Path, default=ART / "eval_35b_heldout_ids.npy")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    ART.mkdir(parents=True, exist_ok=True)
    tok = BC.load_tokenizer()

    ref = set()
    for f in ("router_calib.txt", "ple_freq_corpus.txt"):
        ref |= gram_set((DATA / f).read_text(encoding="utf-8"))
    print("reference 8-grams:", len(ref), flush=True)

    chunks = []
    chunks += take(tok, wikitext_docs(), args.per_domain, args.seq, rng, ref, "en")
    es = repo_docs("es")
    print("candidate ES files:", len(es), flush=True)
    es_chunks = take(tok, es, args.per_domain, args.seq, rng, ref, "es")
    if len(es_chunks) < args.per_domain:  # repo ES docs are fully contained in the calibration corpus -> disclosed fallback
        print(f"[es] repo yielded {len(es_chunks)}/{args.per_domain}; falling back to Spanish Wikipedia technical articles", flush=True)
        es_chunks += take(tok, eswiki_docs(), args.per_domain - len(es_chunks), args.seq, rng, ref, "es")
    chunks += es_chunks
    cd = repo_docs("code")
    print("candidate code files:", len(cd), flush=True)
    chunks += take(tok, cd, args.per_domain, args.seq, rng, ref, "code")
    chunks += take(tok, think_docs(tok, 6, [5000, 40000]), args.per_domain, args.seq, rng, ref, "think",
                   min_tokens=args.seq * 3, aligned_first=True)

    need = args.per_domain * len(DOMAINS)
    by = {d: sum(c["domain"] == d for c in chunks) for d in DOMAINS}
    print("per-domain counts:", by, flush=True)
    if len(chunks) != need:
        print(f"[ERROR] only {len(chunks)}/{need} chunks passed dedup -> not writing outputs", flush=True)
        return 2
    ids = np.asarray([c["ids"] for c in chunks], dtype=np.int32)
    assert ids.shape == (need, args.seq)
    np.save(args.out_ids, ids)
    meta = {"seq": args.seq, "per_domain": args.per_domain, "seed": args.seed, "max_overlap": MAX_OVERLAP,
            "tokenizer": "models/qwen4_35b_meta", "reference_8grams": len(ref),
            "chunks": [{"index": i, "domain": c["domain"], "source": c["source"], "overlap_8gram": c["overlap"],
                        "text": c["text"]} for i, c in enumerate(chunks)]}
    (ART / "eval_heldout_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved", args.out_ids.name, ids.shape, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
