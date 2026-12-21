#!/usr/bin/env python3
"""Construye los splits disjuntos de la escalera a partir de JSONL normalizados (formato en ladder/splits.py).

    python3 scripts/build_8domain_splits.py --inputs data/raw/*.jsonl --force-holdout data/reserved_families.txt \
        --out data/splits [--holdout-frac 0.15] [--window 32]

Escribe holdout.jsonl, train_docs.jsonl (solo ple_corpus / healing_train), lora_train_<dominio>.jsonl y report.json.
Los datos (data/) no se versionan; report.json sí puede citarse en artifacts/ porque son recuentos reales."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import _path  # noqa: F401
from ladder import splits

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", nargs="+", required=True)
ap.add_argument("--force-holdout", help="fichero con una familia reservada por línea (benchmark-v2)")
ap.add_argument("--out", required=True)
ap.add_argument("--holdout-frac", type=float, default=0.15)
ap.add_argument("--window", type=int, default=32)
ap.add_argument("--seed", type=int, default=1234)
a = ap.parse_args()

records = []
for pat in a.inputs:
    for f in sorted(glob.glob(pat)):
        with open(f, encoding="utf-8") as fh:
            records += [json.loads(line) for line in fh if line.strip()]
force = set()
if a.force_holdout:
    force = {x.strip() for x in Path(a.force_holdout).read_text(encoding="utf-8").splitlines() if x.strip()}
res = splits.split(records, a.holdout_frac, a.seed, force, a.window)
pairs = [r for v in res["train_pairs"].values() for r in v]
splits.assert_disjoint(res["holdout"], res["train_docs"], pairs)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def dump(name: str, rows: list[dict]) -> None:
    with open(out / name, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({**{k: v for k, v in r.items() if k != "_sha"}, "sha256": r["_sha"]}, ensure_ascii=False) + "\n")


dump("holdout.jsonl", res["holdout"])
dump("train_docs.jsonl", res["train_docs"])
for d, rows in res["train_pairs"].items():
    dump(f"lora_train_{d}.jsonl", rows)
(out / "report.json").write_text(json.dumps({**res["report"], "dropped_reasons": res["dropped"][:200]}, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res["report"], ensure_ascii=False))
