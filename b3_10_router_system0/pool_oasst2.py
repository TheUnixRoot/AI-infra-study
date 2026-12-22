#!/usr/bin/env python3
"""Distillation pool: every Spanish opening prompt of OASST2 not in the held-out sample (see SPEC.md, phase 2).

python -I pool_oasst2.py <oasst2_ready.messages.jsonl.gz> <heldout/sample.jsonl> <out.jsonl>
"""
import gzip
import json
import sys


def norm(text):
    return " ".join(text.lower().split())[:1500]


sample = [json.loads(line) for line in open(sys.argv[2], encoding="utf-8")]
held = {norm(r["text"]) for r in sample}
ids, rows, seen = {r["id"] for r in sample}, [], set()
with gzip.open(sys.argv[1], "rt", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d.get("role") != "prompter" or d.get("parent_id") is not None or d.get("lang") != "es" or d.get("deleted"):
            continue
        text = d["text"].strip()
        key = norm(text)
        if text and d["message_id"] not in ids and key not in held and key not in seen:
            seen.add(key)
            rows.append({"id": d["message_id"], "text": text})
rows.sort(key=lambda r: r["id"])
with open(sys.argv[3], "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(rows)} prompts, {sum(len(norm(r['text'])) for r in rows)} chars -> {sys.argv[3]}")
