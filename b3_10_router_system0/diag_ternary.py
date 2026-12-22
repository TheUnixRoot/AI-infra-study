#!/usr/bin/env python3
"""EXPLORATORY (run after seeing the results): why does ternary beat FP32? Same configuration and seeds as system0.py.

    python diag_ternary.py --gateway /ruta/al/gateway

Variants of FP32: `zero-unseen` sets to zero the table rows of buckets no training text touches (they only hold
initialisation noise, which the ternary threshold happens to remove). Also reports train accuracy (overfitting).
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np

import system0 as s

warnings.filterwarnings("ignore", category=FutureWarning)
ap = argparse.ArgumentParser()
ap.add_argument("--gateway", required=True, type=Path)
bench = ap.parse_args().gateway / "out/bench"
recs = json.loads((bench / "lh-records.json").read_text(encoding="utf-8"))
kw = json.loads((bench / "lh-keywords.json").read_text(encoding="utf-8"))
quality = json.loads((s.HERE / "artifacts/quality.json").read_text(encoding="utf-8"))
domains, kwi = kw["domains"], {x["id"]: x for x in kw["items"]}
y = np.array([domains.index(r["labels"][0]) for r in recs])
fam = np.array([r["family"] for r in recs])
split = np.array([r["split"] for r in recs])
S = np.log1p(np.array([[kwi[r["id"]]["signals"][k] for k in domains] for r in recs], np.float32))
idx = {n: np.where(split == n)[0] for n in ("train", "reserved", "heldout")}
hashes = [s.ngram_hashes(r["prod"]) for r in recs]
report = {"exploratory": True}
for prefix, extra in (("C", None), ("D-C", S)):
    cfg = quality["chosen"][prefix]
    X = s.hashed(hashes, cfg["B"])
    seen = np.asarray(X[idx["train"]].sum(0)).ravel() > 0
    res = {}
    for seed in range(s.SEEDS):
        args = lambda i: (X[i], None if extra is None else extra[i])
        fp = s.train(*args(idx["train"]), y[idx["train"]], cfg["d"], cfg["wd"], seed, False)
        tq = s.train(*args(idx["train"]), y[idx["train"]], cfg["d"], cfg["wd"], seed, True)
        zero = {**fp, "E": fp["E"] * seen[:, None]}
        for name, p, q in (("fp32", fp, False), ("fp32 zero-unseen", zero, False), ("ter", tq, True)):
            for n, i in idx.items():
                res.setdefault(name, {}).setdefault(n, []).append((s.forward(p, *args(i), q)[0].argmax(1) == y[i]))
    correct = {m: {n: np.mean(v, axis=0) for n, v in d.items()} for m, d in res.items()}
    report[prefix] = {"buckets_seen_in_train": round(float(seen.mean()), 3),
                      "acc": {m: {n: round(float(c.mean()), 4) for n, c in d.items()} for m, d in correct.items()},
                      "ter_minus_fp32_zero_unseen": {n: s.boot_delta(correct["ter"][n], correct["fp32 zero-unseen"][n], fam[idx[n]])
                                                     for n in ("reserved", "heldout")}}
    print(prefix, json.dumps(report[prefix]))
(s.HERE / "artifacts/diag_ternary.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
