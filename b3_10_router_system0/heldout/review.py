#!/usr/bin/env python3
"""Human check of the AI labels (PROTOCOL.md): 40 random prompts, labelled blind.

python review.py sheet   writes revision_humana.csv (empty `etiqueta` column; does not overwrite it)
python review.py score   agreement and Cohen's kappa against labels.jsonl
"""
import collections
import csv
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHEET = HERE / "revision_humana.csv"


def read(name):
    return [json.loads(line) for line in (HERE / name).read_text(encoding="utf-8").splitlines()]


if sys.argv[1] == "sheet":
    if SHEET.exists():
        sys.exit(f"{SHEET.name} already exists")
    with SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "etiqueta", "prompt"])
        for r in random.Random(1).sample(read("sample.jsonl"), 40):
            w.writerow([r["id"], "", r["text"]])
else:
    ai = {r["id"]: r["label"] for r in read("labels.jsonl")}
    with SHEET.open(encoding="utf-8-sig", newline="") as f:
        pairs = [(ai[r["id"]], r["etiqueta"].strip().upper()) for r in csv.DictReader(f) if r["etiqueta"].strip()]
    n = len(pairs)
    if not n:
        sys.exit("no labels filled in")
    po = sum(a == b for a, b in pairs) / n
    left, right = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(left[k] * right[k] for k in left) / n**2
    print(f"n={n}  agreement={po:.1%}  kappa={(po - pe) / (1 - pe) if pe < 1 else 1.0:.2f}")
