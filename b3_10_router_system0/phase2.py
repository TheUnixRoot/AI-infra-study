#!/usr/bin/env python3
"""B3.10 phase 2 (SPEC.md): real held-out and distillation of the production router into D-C-ter. CPU only, offline.

    python phase2.py --gateway /ruta/al/gateway

Needs <gateway>/out/bench/{oasst-test,oasst-pool}-* built with the gateway's linear-heads scripts. Writes aggregates only.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import system0 as s

warnings.filterwarnings("ignore", category=FutureWarning)
SIZES = [250, 500, 1000, 2000, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", required=True, type=Path)
    bench = ap.parse_args().gateway / "out/bench"

    def load(name):
        return json.loads((bench / name).read_text(encoding="utf-8"))

    quality = json.loads((s.HERE / "artifacts/quality.json").read_text(encoding="utf-8"))
    domains = load("lh-keywords.json")["domains"]
    sets = {}
    for key, prefix in (("syn", "lh"), ("test", "oasst-test"), ("pool", "oasst-pool")):
        recs = load(f"{prefix}-records.json")
        entry = {"recs": recs, "text": np.array([r["prod"] for r in recs], dtype=object),
                 "hashes": [s.ngram_hashes(r["prod"]) for r in recs]}
        if key != "pool":
            kw = {x["id"]: x for x in load(f"{prefix}-keywords.json")["items"]}
            entry["kw"] = kw
        else:  # the keyword signals of the pool are computed the same way
            kw = {x["id"]: x for x in load("oasst-pool-keywords.json")["items"]}
        entry["S"] = np.log1p(np.array([[kw[r["id"]]["signals"][k] for k in domains] for r in recs], np.float32))
        prod = {p["id"]: p for p in load(f"{prefix}-prod.json")}
        entry["prod"] = [prod[r["id"]] for r in recs]
        sets[key] = entry
    syn, test, pool = sets["syn"], sets["test"], sets["pool"]
    split = np.array([r["split"] for r in syn["recs"]])
    tr, res = np.where(split == "train")[0], np.where(split == "reserved")[0]
    fam_res = np.array([r["family"] for r in syn["recs"]])[res]
    y_syn = np.array([domains.index(r["labels"][0]) for r in syn["recs"]])
    y_res = y_syn[res]

    gold = {json.loads(line)["id"]: json.loads(line)["label"]
            for line in (s.HERE / "heldout/labels.jsonl").read_text(encoding="utf-8").splitlines()}
    labels = [gold[r["id"]] for r in test["recs"]]
    ins = np.array([i for i, l in enumerate(labels) if l != "OTRO"])
    y_test = np.array([domains.index(labels[i]) for i in ins])
    is_in = np.array([l != "OTRO" for l in labels])
    ids_in = np.arange(len(ins))  # every real prompt is its own bootstrap unit

    def margin(p):
        top = np.sort(p, axis=1)
        return top[:, -1] - top[:, -2]

    def softmax(z):
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    models = {}  # name -> (list of top-1 arrays on the 320, list of margins, list of top-1 on reserved or None)

    def production(decisions):
        top = np.array([domains.index(d["top1"]) for d in decisions])
        return top, margin(np.array([list(d["weights"].values()) for d in decisions]))

    top, m = production(test["prod"])
    models["production"] = ([top], [m], None)
    raw = {p["id"]: p for p in load("oasst-test-prod-raw.json")}
    top_raw, m_raw = production([raw[r["id"]] for r in test["recs"]])
    models["production raw query"] = ([top_raw], [m_raw], None)
    signals = np.expm1(test["S"])
    models["REF keywords"] = ([np.array([domains.index(test["kw"][r["id"]]["top1"]) for r in test["recs"]])],
                              [margin(signals)], None)

    # Phase 1 models, not retrained on anything real.
    C = quality["chosen"]["A"]["C"]
    vec = [TfidfVectorizer(analyzer="char", ngram_range=(3, 5), sublinear_tf=True),
           TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)]
    Z = sparse.hstack([v.fit_transform(syn["text"][tr]) for v in vec]).tocsr()
    clf = LogisticRegression(C=C, max_iter=3000).fit(Z, y_syn[tr])
    pr = clf.predict_proba(sparse.hstack([v.transform(test["text"]) for v in vec]).tocsr())
    models["A tfidf"] = ([clf.classes_[pr.argmax(1)]], [margin(pr)], None)

    def family_c(cfg, use_kw, extra_hashes, extra_S, extra_y):
        X_tr = s.hashed([syn["hashes"][i] for i in tr] + extra_hashes, cfg["B"])
        S_tr = None if not use_kw else np.concatenate([syn["S"][tr], extra_S])
        y_tr = np.concatenate([y_syn[tr], extra_y]).astype(int)
        X_te, X_res = s.hashed(test["hashes"], cfg["B"]), s.hashed([syn["hashes"][i] for i in res], cfg["B"])
        tops, margins, tops_res = [], [], []
        for seed in range(s.SEEDS):
            p = s.dequant(s.export(s.train(X_tr, S_tr, y_tr, cfg["d"], cfg["wd"], seed, True), "ter"))
            z = s.forward(p, X_te, test["S"] if use_kw else None, False)[0]
            tops.append(z.argmax(1))
            margins.append(margin(softmax(z)))
            tops_res.append(s.forward(p, X_res, syn["S"][res] if use_kw else None, False)[0].argmax(1))
        return tops, margins, tops_res

    none = ([], np.zeros((0, 8), np.float32), np.zeros(0, int))
    models["C-ter"] = family_c(quality["chosen"]["C"], False, *none)
    models["D-C-ter"] = family_c(quality["chosen"]["D-C"], True, *none)

    # Distillation: teacher = production top-1 on the pool, nested subsamples.
    order = np.random.default_rng(0).permutation(len(pool["recs"]))
    teacher = np.array([domains.index(d["top1"]) for d in pool["prod"]])
    for n in SIZES:
        idx = order[:n]
        name = f"D-C-ter distilled {len(idx)}"
        models[name] = family_c(quality["chosen"]["D-C"], True, [pool["hashes"][i] for i in idx], pool["S"][idx], teacher[idx])
        print("trained", name, flush=True)
    full = f"D-C-ter distilled {len(order)}"

    correct = {m: np.mean([t[ins] == y_test for t in v[0]], axis=0) for m, v in models.items()}
    teacher_top = models["production"][0][0]
    report = {"spec": "SPEC.md (phase 2)", "labels": "AI-labelled, pending human review",
              "n": {"test": len(labels), "in_domain": int(len(ins)), "pool": len(order)},
              "in_domain_by_label": {d: int((y_test == k).sum()) for k, d in enumerate(domains)},
              "teacher_pool_distribution": {d: round(float((teacher == k).mean()), 3) for k, d in enumerate(domains)},
              "keywords_without_signal": round(float((signals.sum(1) == 0).mean()), 3), "eval": {}}
    print(f"\nreal held-out: {len(ins)} in domain of {len(labels)}; pool {len(order)}")
    for m, v in models.items():
        row = {"top1_in_domain": round(float(correct[m].mean()), 4),
               "recall": {d: round(float(correct[m][y_test == k].mean()), 3) for k, d in enumerate(domains) if (y_test == k).any()},
               "vs_ref": s.boot_delta(correct[m], correct["REF keywords"], ids_in),
               "vs_production": s.boot_delta(correct[m], correct["production"], ids_in),
               "agreement_with_production": round(float(np.mean([t == teacher_top for t in v[0]])), 4),
               "otro_margin_auroc": round(float(np.mean([roc_auc_score(is_in, mg) for mg in v[1]])), 3)}
        if v[2] is not None:
            row["reserved_synthetic"] = round(float(np.mean([t == y_res for t in v[2]])), 4)
        report["eval"][m] = row
        d, p = row["vs_ref"], row.get("reserved_synthetic")
        print(f"  {m:24s} {100 * row['top1_in_domain']:5.1f}  vsREF %+5.1f [%+5.1f, %+5.1f]" % (100 * d["delta"], *[100 * x for x in d["ci95"]]),
              f"agree {100 * row['agreement_with_production']:5.1f}  auroc {row['otro_margin_auroc']:.2f}",
              "" if p is None else f" reserved {100 * p:5.1f}")

    res_correct = {m: np.mean([t == y_res for t in models[m][2]], axis=0) for m in ("D-C-ter", full)}
    g5 = s.boot_delta(correct[full], correct["D-C-ter"], ids_in)
    g6 = s.boot_delta(res_correct[full], res_correct["D-C-ter"], fam_res)
    report["G5 distilled - plain, real held-out"] = {**g5, "pass": bool(g5["delta"] >= 0.05 and g5["ci95"][0] > 0)}
    report["G6 distilled - plain, reserved"] = {**g6, "pass": bool(g6["delta"] >= -0.02)}
    report["raw - normalized, production"] = s.boot_delta(correct["production raw query"], correct["production"], ids_in)
    for k in ("G5 distilled - plain, real held-out", "G6 distilled - plain, reserved", "raw - normalized, production"):
        print(k, report[k])
    (s.HERE / "artifacts/phase2.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
