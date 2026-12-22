#!/usr/bin/env python3
"""Blind sample of real Spanish prompts (see PROTOCOL.md). python sample_oasst2.py <oasst2_ready.messages.jsonl.gz> <out.jsonl>"""
import gzip
import json
import random
import sys

rows, seen = [], set()
with gzip.open(sys.argv[1], "rt", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d.get("role") != "prompter" or d.get("parent_id") is not None or d.get("lang") != "es" or d.get("deleted"):
            continue
        text = d["text"].strip()
        if text and text not in seen:
            seen.add(text)
            rows.append({"id": d["message_id"], "text": text})
rows.sort(key=lambda r: (len(r["text"]), r["id"]))
rng, sample, n = random.Random(0), [], len(rows)
for q in range(4):
    sample += rng.sample(rows[q * n // 4:(q + 1) * n // 4], min(80, (q + 1) * n // 4 - q * n // 4))
rng.shuffle(sample)
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for r in sample:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{n} unique Spanish opening prompts, {len(sample)} sampled -> {sys.argv[2]}")
