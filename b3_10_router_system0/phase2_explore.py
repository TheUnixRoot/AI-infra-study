#!/usr/bin/env python3
"""EXPLORATORY (after seeing phase2.py): distilled linear baselines, and FP32/INT8/ternary of the distilled D-C model.

    python phase2_explore.py --gateway /ruta/al/gateway

Linear hyperparameters are picked by agreement with the teacher on 20 % of the pool, never on the held-out.
"""
import argparse
import gzip
import json
import warnings
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import system0 as s

warnings.filterwarnings("ignore", category=FutureWarning)
ap = argparse.ArgumentParser()
ap.add_argument("--gateway", required=True, type=Path)
bench = ap.parse_args().gateway / "out/bench"
load = lambda n: json.loads((bench / n).read_text(encoding="utf-8"))
quality = json.loads((s.HERE / "artifacts/quality.json").read_text(encoding="utf-8"))
domains = load("lh-keywords.json")["domains"]


def bundle(prefix):
    recs = load(f"{prefix}-records.json")
    kw = {x["id"]: x for x in load(f"{prefix}-keywords.json")["items"]}
    prod = {p["id"]: p for p in load(f"{prefix}-prod.json")}
    return {"ids": [r["id"] for r in recs], "split": np.array([r["split"] for r in recs]),
            "fam": np.array([r["family"] for r in recs]), "text": np.array([r["prod"] for r in recs], dtype=object),
            "hashes": [s.ngram_hashes(r["prod"]) for r in recs], "labels": [r["labels"] for r in recs],
            "S": np.log1p(np.array([[kw[r["id"]]["signals"][k] for k in domains] for r in recs], np.float32)),
            "teacher": np.array([domains.index(prod[r["id"]]["top1"]) for r in recs])}


syn, test, pool = bundle("lh"), bundle("oasst-test"), bundle("oasst-pool")
gold = {x["id"]: x["label"] for x in map(json.loads, (s.HERE / "heldout/labels.jsonl").read_text(encoding="utf-8").splitlines())}
ins = np.array([i for i, x in enumerate(test["ids"]) if gold[x] != "OTRO"])
y_test = np.array([domains.index(gold[test["ids"][i]]) for i in ins])
tr, res = np.where(syn["split"] == "train")[0], np.where(syn["split"] == "reserved")[0]
y_tr = np.array([domains.index(syn["labels"][i][0]) for i in tr])
y_res = np.array([domains.index(syn["labels"][i][0]) for i in res])
order = np.random.default_rng(0).permutation(len(pool["ids"]))
val, fit = order[: len(order) // 5], order[len(order) // 5:]
report = {"exploratory": True, "eval": {}}
correct = {}


def record(name, tops_test, tops_res, **extra):
    correct[name] = np.mean([t[ins] == y_test for t in tops_test], axis=0)
    row = {"top1_real": round(float(correct[name].mean()), 4),
           "reserved_synthetic": round(float(np.mean([t == y_res for t in tops_res])), 4), **extra}
    report["eval"][name] = row
    print(f"{name:28s}", json.dumps(row), flush=True)


# Linear models on synthetic + teacher-labelled real prompts.
def features(name, idx_pool, B):
    if name == "A tfidf":
        vec = [TfidfVectorizer(analyzer="char", ngram_range=(3, 5), sublinear_tf=True, min_df=2),
               TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2)]
        texts = np.concatenate([syn["text"][tr], pool["text"][idx_pool]])
        Z = sparse.hstack([v.fit_transform(texts) for v in vec]).tocsr()
        return Z, lambda d, i: sparse.hstack([v.transform(d["text"][i]) for v in vec]).tocsr()
    def x(d, i):
        return sparse.hstack([s.hashed([d["hashes"][k] for k in i], B), sparse.csr_matrix(d["S"][i])]).tocsr()
    return sparse.vstack([x(syn, tr), x(pool, idx_pool)]).tocsr(), x


for name, grid in (("A tfidf", [(None, C) for C in (1.0, 10.0, 100.0)]),
                   ("D-B hash-linear+kw", [(B, C) for B in (4096, 16384) for C in (1.0, 10.0, 100.0)])):
    def agreement(h):
        Z, x = features(name, fit, h[0])
        clf = LogisticRegression(C=h[1], max_iter=1000).fit(Z, np.concatenate([y_tr, pool["teacher"][fit]]))
        return (clf.predict(x(pool, val)) == pool["teacher"][val]).mean()

    B, C = max(grid, key=agreement)
    Z, x = features(name, order, B)
    clf = LogisticRegression(C=C, max_iter=1000).fit(Z, np.concatenate([y_tr, pool["teacher"][order]]))
    step = np.abs(clf.coef_).max() / 127
    q = np.round(clf.coef_ / step).astype(np.int8)
    size = len(gzip.compress(q.tobytes(), 9))
    x_te, x_res = x(test, np.arange(len(test["ids"]))), x(syn, res)
    int8 = lambda M: clf.classes_[(M @ (q.T.astype(np.float32) * np.float32(step)) + clf.intercept_).argmax(1)]
    record(f"{name} distilled", [clf.predict(x_te)], [clf.predict(x_res)], B=B, C=C)
    record(f"{name} distilled int8", [int8(x_te)], [int8(x_res)], int8_weights_gzip_kib=round(size / 1024))

# The same D-C network in three precisions, distilled on the whole pool.
cfg = quality["chosen"]["D-C"]
X = lambda d, i: s.hashed([d["hashes"][k] for k in i], cfg["B"])
X_fit = sparse.vstack([X(syn, tr), X(pool, order)]).tocsr()
S_fit = np.concatenate([syn["S"][tr], pool["S"][order]])
y_fit = np.concatenate([y_tr, pool["teacher"][order]]).astype(int)
X_te, X_res = X(test, np.arange(len(test["ids"]))), X(syn, res)
runs, sizes = {"fp32": ([], []), "int8": ([], []), "ter": ([], [])}, {}
for seed in range(s.SEEDS):
    fp = s.train(X_fit, S_fit, y_fit, cfg["d"], cfg["wd"], seed, False)
    tq = s.train(X_fit, S_fit, y_fit, cfg["d"], cfg["wd"], seed, True)
    for precision, p in (("fp32", fp), ("int8", fp), ("ter", tq)):
        out = s.export(p, precision)
        q = s.dequant(out)
        runs[precision][0].append(s.forward(q, X_te, test["S"], False)[0].argmax(1))
        runs[precision][1].append(s.forward(q, X_res, syn["S"][res], False)[0].argmax(1))
        if seed == 0:
            sizes[precision] = round(len(gzip.compress(s.packed_bytes(out, precision), 9)) / 1024)
for precision, (a, b) in runs.items():
    record(f"D-C-{precision} distilled", a, b, gzip_kib=sizes[precision])
unit = np.arange(len(ins))
report["ter - fp32, real"] = s.boot_delta(correct["D-C-ter distilled"], correct["D-C-fp32 distilled"], unit)
for name in ("D-C-int8 distilled", "A tfidf distilled int8", "D-B hash-linear+kw distilled int8"):
    report[f"D-C-ter - {name}, real"] = s.boot_delta(correct["D-C-ter distilled"], correct[name], unit)
print({k: v for k, v in report.items() if k != "eval"})
(s.HERE / "artifacts/phase2_explore.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
