#!/usr/bin/env python
"""8 extra EN held-out chunks (WikiText-2 test, articles NOT used by build_eval_heldout), same dedup vs calibration corpora.
Writes artifacts/eval_en_extra_ids.npy [8,256] and artifacts/eval_en_extra_meta.json."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_eval_heldout as B  # noqa: E402

import numpy as np  # noqa: E402

BC, ART, DATA = B.BC, B.ART, B.DATA


def main() -> int:
    seq, n = 256, 8
    tok = BC.load_tokenizer()
    ref = set()
    for f in ("router_calib.txt", "ple_freq_corpus.txt"):
        ref |= B.gram_set((DATA / f).read_text(encoding="utf-8"))
    used = {c["source"] for c in json.loads((ART / "eval_heldout_meta.json").read_text(encoding="utf-8"))["chunks"]}
    docs = [d for d in B.wikitext_docs() if d[0] not in used]
    print("articulos candidatos (sin usar):", len(docs), flush=True)
    got = B.take(tok, docs, n, seq, random.Random(777), ref, "en")
    if len(got) < n:
        print("[ERROR] solo", len(got), "chunks", flush=True)
        return 2
    np.save(ART / "eval_en_extra_ids.npy", np.asarray([c["ids"] for c in got], dtype=np.int32))
    (ART / "eval_en_extra_meta.json").write_text(json.dumps({"seq": seq, "chunks": [
        {"index": i, "domain": "en", "source": c["source"], "overlap_8gram": c["overlap"], "text": c["text"]}
        for i, c in enumerate(got)]}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("guardado", n, "chunks EN extra", [c["source"].split("#")[1] for c in got], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
