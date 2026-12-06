#!/usr/bin/env python
"""Generic basic-facts supplement for the PLE frequency corpus (EN + ES). 0 EUR, HTTP streaming only.

The v2 corpus had ~0 occurrences of everyday trivia phrasing ("capital of France", "chemical symbol"). This adds generic factual text
WITHOUT targeting the battery prompts (no searching for specific facts): SQuAD contexts (Wikipedia paragraphs), TriviaQA question/answer
pairs, ARC-Easy science questions and Spanish Wikipedia article introductions. De-duplicated (8-gram) against v1 corpora and the held-out.
Output: data_v2/ple_facts_v2.txt (+ _meta.json).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_calib_v2 as C2  # noqa: E402
import build_eval_heldout as B  # noqa: E402

BC, ART, DATA = C2.BC, C2.ART, C2.DATA
OUT = C2.OUTD
TARGET = {"squad": 150_000, "trivia_qa": 120_000, "arc_easy": 80_000, "eswiki_intro": 200_000}


def collect(name, src, extract, tok, need, ref, min_chars=0):
    docs, have, seen = [], 0, set()
    tries = 0
    while have < need and tries < 300:
        tries += 1
        off, rows = src.page()
        if off is None:
            break
        for r in rows:
            t = extract(r)
            if not t or len(t) < min_chars or t in seen:
                continue
            seen.add(t)
            if B.overlap(t, ref) >= B.MAX_OVERLAP:
                continue
            n = len(BC.encode(tok, t))
            docs.append(t); have += n
            if have >= need:
                break
    print(f"  [{name}] {len(docs)} docs, {have:,} tokens (objetivo {need:,})", flush=True)
    return docs


def main() -> int:
    tok = BC.load_tokenizer()
    ref = set()
    for f in (DATA / "router_calib.txt", DATA / "ple_freq_corpus.txt"):
        ref |= B.gram_set(f.read_text(encoding="utf-8"))
    for p in (ART / "eval_heldout_meta.json", ART / "eval_en_extra_meta.json"):
        for c in json.loads(p.read_text(encoding="utf-8"))["chunks"]:
            ref |= B.gram_set(c["text"])
    docs, meta = [], []

    def add(name, ds):
        for d in ds:
            docs.append(d); meta.append({"source": name, "domain": "es" if name == "eswiki_intro" else "en"})

    s = C2.Src("squad", "rajpurkar/squad", "plain_text", "train", 11)
    add("squad", collect("squad", s, lambda r: r.get("context"), tok, TARGET["squad"], ref, 500))
    # TriviaQA rows are huge for the rows API (HTTP 500 at 100 rows/page): NQ-Open gives the same kind of short factual QA
    s = C2.Src("nq_open", "google-research-datasets/nq_open", "nq_open", "train", 12)
    ans = lambda a: ", ".join(a) if isinstance(a, list) else str(a)  # noqa: E731
    add("nq_open", collect("nq_open", s, lambda r: f"Q: {r['question']}?\nA: {ans(r['answer'])}", tok, TARGET["trivia_qa"], ref))
    s = C2.Src("arc_easy", "allenai/ai2_arc", "ARC-Easy", "train", 13)

    def arc(r):
        ch = r["choices"]
        ans = dict(zip(ch["label"], ch["text"])).get(r["answerKey"], "")
        return f"Question: {r['question']}\nChoices: " + "; ".join(ch["text"]) + f"\nAnswer: {ans}"
    add("arc_easy", collect("arc_easy", s, arc, tok, TARGET["arc_easy"], ref))
    s = C2.Src("eswiki", "wikimedia/wikipedia", "20231101.es", "train", 14)
    add("eswiki_intro", collect("eswiki_intro", s, lambda r: r["text"][:1800] if len(r["text"]) > 800 else None, tok, TARGET["eswiki_intro"], ref))
    random.Random(7).shuffle(order := list(range(len(docs))))
    (OUT / "ple_facts_v2.txt").write_text(C2.SEP.join(docs[i].replace(C2.SEP, " ") for i in order), encoding="utf-8", newline="")
    (OUT / "ple_facts_v2_meta.json").write_text(json.dumps([meta[i] for i in order]), encoding="utf-8")
    n = sum(len(BC.encode(tok, d)) for d in docs)
    print(f"facts: {len(docs)} docs, {n:,} tokens -> data_v2/ple_facts_v2.txt", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
