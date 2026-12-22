#!/usr/bin/env python3
"""B3.10: local routers against the keyword heuristic (see SPEC.md). CPU only, offline.

    python system0.py --gateway /ruta/al/gateway [--smoke-test]

Reads the private prompts from <gateway>/out/bench/lh-{records,keywords,prod}.json. Writes aggregate metrics to artifacts/
and, for the latency benchmark, models to a temporary directory (they are trained on private prompts: never commit them).
"""
import argparse
import gzip
import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore", category=FutureWarning)
HERE = Path(__file__).resolve().parent
CS = [0.1, 1.0, 10.0, 100.0, 1000.0]
GRID = [(B, d, wd) for B in (4096, 16384) for d in (32, 64) for wd in (1e-4, 1e-2)]
SEEDS, EPOCHS, LR, FOLDS, BOOT = 5, 200, 0.01, 5, 10000


def ngram_hashes(text):
    """FNV-1a over the code points of every 3..5-gram of ' text ' (latency.mjs does exactly the same)."""
    cps = [ord(c) for c in f" {text} "]
    out = []
    for n in (3, 4, 5):
        for i in range(len(cps) - n + 1):
            h = 2166136261
            for cp in cps[i:i + n]:
                h = ((h ^ cp) * 16777619) & 0xFFFFFFFF
            out.append(h)
    return out


def hashed(hashes, B):
    rows, cols, vals = [], [], []
    for r, hs in enumerate(hashes):
        idx, count = np.unique(np.array(hs, dtype=np.uint64) % B, return_counts=True)
        count = count / np.linalg.norm(count)
        rows += [r] * len(idx)
        cols += idx.astype(int).tolist()
        vals += count.tolist()
    return sparse.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(len(hashes), B))


def ternary(w):
    delta = 0.7 * np.abs(w).mean()
    mask = np.abs(w) > delta
    alpha = np.abs(w[mask]).mean() if mask.any() else 0.0
    return (np.sign(w) * mask).astype(np.float32), np.float32(alpha)


def forward(p, X, S, quant):
    E, W1 = p["E"], p["W1"]
    if quant:
        E, W1 = (lambda t: t[0] * t[1])(ternary(E)), (lambda t: t[0] * t[1])(ternary(W1))
    P = X @ E
    if S is not None:
        P = np.concatenate([P, S], axis=1)
    A = P @ W1 + p["b1"]
    H = np.maximum(A, 0)
    return H @ p["W2"] + p["b2"], (P, A, H, W1)


def train(X, S, y, d, wd, seed, quant):
    """Family C, full batch Adam. quant=True: ternary table and hidden layer with straight-through gradients."""
    rng = np.random.default_rng(seed)
    din = d + (0 if S is None else S.shape[1])
    p = {"E": rng.normal(0, 0.5, (X.shape[1], d)).astype(np.float32),
         "W1": rng.normal(0, (2 / din) ** 0.5, (din, d)).astype(np.float32), "b1": np.zeros(d, np.float32),
         "W2": rng.normal(0, (1 / d) ** 0.5, (d, 8)).astype(np.float32), "b2": np.zeros(8, np.float32)}
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v2 = {k: np.zeros_like(v) for k, v in p.items()}
    Y = np.eye(8, dtype=np.float32)[y]
    Xt = X.T.tocsr()
    for t in range(1, EPOCHS + 1):
        logits, (P, A, H, W1) = forward(p, X, S, quant)
        z = logits - logits.max(1, keepdims=True)
        prob = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        g_out = (prob - Y) / len(y)
        g_H = (g_out @ p["W2"].T) * (A > 0)
        g = {"W2": H.T @ g_out + wd * p["W2"], "b2": g_out.sum(0), "W1": P.T @ g_H + wd * p["W1"], "b1": g_H.sum(0),
             "E": Xt @ (g_H @ W1.T)[:, :d] + wd * p["E"]}
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
            p[k] -= (LR * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)).astype(np.float32)
    return p


def export(p, precision):
    """Weights as they would ship: {name: (stored array, scale)}. Biases and, for ternary, the 8-class head stay FP32."""
    out = {}
    for k, w in p.items():
        if precision == "int8" and k in ("E", "W1", "W2"):
            s = np.float32(np.abs(w).max() / 127)
            out[k] = (np.round(w / s).astype(np.int8), s)
        elif precision == "ter" and k in ("E", "W1"):
            q, a = ternary(w)
            out[k] = (q.astype(np.int8), a)
        else:
            out[k] = (w.astype(np.float32), np.float32(1))
    return out


def dequant(out):
    return {k: q.astype(np.float32) * s for k, (q, s) in out.items()}


def packed_bytes(out, precision):
    blob = b""
    for k, (q, _) in out.items():
        if precision == "ter" and k in ("E", "W1"):
            u = (q.ravel() + 1).astype(np.uint8)
            u = np.pad(u, (0, -len(u) % 4))
            blob += (u[0::4] | u[1::4] << 2 | u[2::4] << 4 | u[3::4] << 6).tobytes()
        else:
            blob += q.tobytes()
    return blob


def boot_delta(a, b, fam):
    """Paired family bootstrap of mean(a - b); a and b are per-item correctness (averaged over seeds)."""
    _, g = np.unique(fam, return_inverse=True)
    n = g.max() + 1
    w = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=BOOT)[:, g].astype(float)
    d = a - b
    lo, hi = np.percentile(w @ d / w.sum(1), [2.5, 97.5])
    return {"delta": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", required=True, type=Path)
    ap.add_argument("--models-dir", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true", help="2 epochs, 1 seed, no artifacts")
    a = ap.parse_args()
    global EPOCHS, SEEDS, GRID, CS
    if a.smoke_test:
        EPOCHS, SEEDS, GRID, CS = 2, 1, GRID[:1], [10.0]

    bench = a.gateway / "out/bench"
    recs = json.loads((bench / "lh-records.json").read_text(encoding="utf-8"))
    kw = json.loads((bench / "lh-keywords.json").read_text(encoding="utf-8"))
    prod = {p["id"]: p for p in json.loads((bench / "lh-prod.json").read_text(encoding="utf-8"))}
    domains, kwi = kw["domains"], {x["id"]: x for x in kw["items"]}
    y = np.array([domains.index(r["labels"][0]) for r in recs])
    fam = np.array([r["family"] for r in recs])
    split = np.array([r["split"] for r in recs])
    text = np.array([r["prod"] for r in recs], dtype=object)
    S = np.log1p(np.array([[kwi[r["id"]]["signals"][k] for k in domains] for r in recs], np.float32))
    tr = np.where(split == "train")[0]
    test = {"reserved": np.where(split == "reserved")[0], "heldout": np.where(split == "heldout")[0]}
    assert not set(fam[tr]) & set(fam[test["reserved"]])
    folds = [(tr[i], tr[j]) for i, j in GroupKFold(FOLDS, shuffle=True, random_state=0).split(tr, groups=fam[tr])]
    hashes = [ngram_hashes(t) for t in text]
    X = {B: hashed(hashes, B) for B in {g[0] for g in GRID} | {4096, 16384}}

    preds = {"REF keywords": [np.array([domains.index(kwi[r["id"]]["top1"]) for r in recs])]}
    preds["production (ceiling)"] = [np.array([domains.index(prod[r["id"]]["top1"]) for r in recs])]
    chosen, everyone = {}, np.arange(len(recs))

    def cv_acc(fit_predict):
        return np.mean(np.concatenate([fit_predict(i, j) == y[j] for i, j in folds]))

    # A: TF-IDF + logistic regression.
    def tfidf(i, j, C):
        vec = [TfidfVectorizer(analyzer="char", ngram_range=(3, 5), sublinear_tf=True),
               TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)]
        Z = sparse.hstack([v.fit_transform(text[i]) for v in vec]).tocsr()
        T = sparse.hstack([v.transform(text[j]) for v in vec]).tocsr()
        return LogisticRegression(C=C, max_iter=3000).fit(Z, y[i]).predict(T)

    C = max(CS, key=lambda c: cv_acc(lambda i, j: tfidf(i, j, c)))
    chosen["A"] = {"C": C}
    preds["A tfidf"] = [tfidf(tr, everyone, C)]

    # B and D-B: hashed n-grams + logistic regression, with or without the keyword signals.
    for name, extra in (("B hash-linear", None), ("D-B hash-linear+kw", S)):
        def linear(i, j, B, C):
            Z = X[B] if extra is None else sparse.hstack([X[B], sparse.csr_matrix(extra)]).tocsr()
            return LogisticRegression(C=C, max_iter=3000).fit(Z[i], y[i]).predict(Z[j])

        B, C = max(((B, C) for B in (4096, 16384) for C in CS), key=lambda h: cv_acc(lambda i, j: linear(i, j, *h)))
        chosen[name] = {"B": B, "C": C}
        preds[name] = [linear(tr, everyone, B, C)]

    # C and D-C: family C. The configuration is picked in FP32 and shared by the three precisions.
    sizes, models_dir = {}, a.models_dir or Path(tempfile.mkdtemp(prefix="b310-"))
    models_dir.mkdir(parents=True, exist_ok=True)
    for prefix, extra in (("C", None), ("D-C", S)):
        def sub(idx, B):
            return X[B][idx], None if extra is None else extra[idx]

        def mlp(i, j, B, d, wd):
            p = train(*sub(i, B), y[i], d, wd, 0, False)
            return forward(p, *sub(j, B), False)[0].argmax(1)

        B, d, wd = max(GRID, key=lambda g: cv_acc(lambda i, j: mlp(i, j, *g)))
        chosen[prefix] = {"B": B, "d": d, "wd": wd}
        runs = {"fp32": [], "int8": [], "ter": []}
        for seed in range(SEEDS):
            fp = train(*sub(tr, B), y[tr], d, wd, seed, False)
            tq = train(*sub(tr, B), y[tr], d, wd, seed, True)
            for precision, p in (("fp32", fp), ("int8", fp), ("ter", tq)):
                out = export(p, precision)
                top = forward(dequant(out), *sub(everyone, B), False)[0].argmax(1)
                runs[precision].append(top)
                if seed == 0:
                    blob = packed_bytes(out, precision)
                    name = f"{prefix}-{precision}"
                    sizes[name] = {"bytes": len(blob), "gzip_bytes": len(gzip.compress(blob, 9))}
                    meta = {"name": name, "B": B, "d": d, "kw": extra is not None,
                            "tensors": {k: {"dtype": str(q.dtype), "shape": q.shape, "scale": float(s)} for k, (q, s) in out.items()},
                            "expected": top.tolist()}
                    (models_dir / f"{name}.json").write_text(json.dumps(meta))
                    for k, (q, _) in out.items():
                        (models_dir / f"{name}.{k}.bin").write_bytes(q.tobytes())
        for precision, v in runs.items():
            preds[f"{prefix}-{precision}"] = v
    (models_dir / "inputs.json").write_text(json.dumps(
        {"texts": text.tolist(), "signals": S.tolist()}))

    report = {"spec": "SPEC.md", "chosen": chosen, "sizes": sizes, "eval": {}}
    for s, te in test.items():
        print(f"\n## {s} (n={len(te)}, families={len(set(fam[te]))}); deltas vs REF keywords")
        correct = {m: np.mean([p[te] == y[te] for p in v], axis=0) for m, v in preds.items()}
        report["eval"][s] = {}
        for m, c in correct.items():
            row = {"acc": round(float(c.mean()), 4)}
            if len(preds[m]) > 1:
                row["acc_seeds"] = [round(float((p[te] == y[te]).mean()), 4) for p in preds[m]]
            if m != "REF keywords":
                row["vs_ref"] = boot_delta(c, correct["REF keywords"], fam[te])
            report["eval"][s][m] = row
            d_ = row.get("vs_ref")
            extra = "" if not d_ else "  Δ %+5.1f [%+5.1f, %+5.1f]" % (100 * d_["delta"], *[100 * v for v in d_["ci95"]])
            size = f"  gzip {sizes[m]['gzip_bytes'] / 1024:6.0f} KiB" if m in sizes else ""
            print(f"  {m:22s} {100 * c.mean():5.1f}{extra}{size}")
        for prefix in ("C", "D-C"):
            report["eval"][s][f"{prefix}: ter - fp32"] = boot_delta(correct[f"{prefix}-ter"], correct[f"{prefix}-fp32"], fam[te])
            print(f"  {prefix}: ter - fp32 = {report['eval'][s][f'{prefix}: ter - fp32']}")
    print("\nchosen:", chosen, "\nmodels for latency.mjs:", models_dir)
    if not a.smoke_test:
        (HERE / "artifacts").mkdir(exist_ok=True)
        (HERE / "artifacts/quality.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
