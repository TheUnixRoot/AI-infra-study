#!/usr/bin/env python3
"""E0a: frozen analysis of the mechanism (M1-M5, S) for the hybrid GDN/GDP checkpoints (lab B3.11).

Input  (JSONL, one record per model x filler x length x seq x layer x head; schema in PREREGISTRATION_E0a.md):
    --heads   e0a_heads.jsonl
    --margins e0a_margins.jsonl   (optional, descriptive only)
Output: JSON with the validity checks, per-mechanism verdicts and the arms to include in E0b.

Only numpy. The thresholds are the pre-registered ones: do not edit them after seeing data
(any change goes to DEVIATIONS.md with a date and a reason).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict

import numpy as np

# ---- pre-registered thresholds (frozen) ----
LENGTHS = (4096, 16384, 24576)
L_MAX = 24576
L_MID = 16384
MODELS = ("gdn", "gdp_v1", "gdp_v2")
GDP_MODELS = ("gdp_v1", "gdp_v2")
A2_EXPANSIVE = 1.001          # M1: ||A_t||_2 above this is expansive
M1_MIN_FRAC_HEADS = 0.05
RATIO_RN_MIN = 1.5            # repetitive vs natural filler norm, at 24K
RATIO_VS_GDN = 1.25           # gdp_v2 relative to gdn
PLATEAU_MAX = 1.10            # norm(24K)/norm(16K) <= this: plateau (M2)
GROWTH_MIN = 1.20             # norm(24K)/norm(16K) >= this: growth (M3)
RHO_MIN = 0.40
BETA2_FRAC_MIN = 0.10         # M5: fraction of beta > 1.9
LATE_FRAC = 0.25             # "late" norm = median of the last 25 % of the trace (a max grows with
                              # the number of samples even for a stationary process: extreme-value bias)
N_BOOT = 2000
SEED = 0


def _rank(x: np.ndarray) -> np.ndarray:
    """Ranks with average ties (for Spearman)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(_rank(x), _rank(y))[0, 1])


def std_coefs(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Standardized OLS coefficients (constant columns -> nan)."""
    sd = X.std(axis=0)
    out = np.full(X.shape[1], np.nan)
    keep = sd > 0
    if keep.sum() == 0 or y.std() == 0:
        return out
    Z = (X[:, keep] - X[:, keep].mean(0)) / sd[keep]
    yz = (y - y.mean()) / y.std()
    beta, *_ = np.linalg.lstsq(Z, yz, rcond=None)
    out[keep] = beta
    return out


def boot_ci(X: np.ndarray, y: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    draws = np.array([std_coefs(X[idx], y[idx]) for idx in (rng.integers(0, n, n) for _ in range(N_BOOT))])
    return np.nanpercentile(draws, 2.5, axis=0), np.nanpercentile(draws, 97.5, axis=0)


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def late_norm(trace) -> float:
    """Median of the last LATE_FRAC of the norm trace (at least one point)."""
    n = max(1, int(math.ceil(len(trace) * LATE_FRAC)))
    return float(np.median(trace[-n:]))


def head_table(records):
    """Aggregate by (model, layer, head): median over seqs of each quantity, per filler and length."""
    agg = defaultdict(lambda: defaultdict(list))
    for r in records:
        key = (r["model"], r["layer"], r["head"])
        tag = (r["filler"], r["length"])
        agg[key][("maxnorm",) + tag].append(max(r["norm_trace"]))
        agg[key][("late",) + tag].append(late_norm(r["norm_trace"]))
        agg[key][("A2",)].append(r["max_A2"])
        for f in ("cos12_median", "alpha_mean", "v_norm_mean", "frac_beta_gt_1_9", "delta_bf16"):
            if r.get(f) is not None:
                agg[key][(f,) + tag].append(r[f])
    return {k: {kk: float(np.median(vv)) if kk != ("A2",) else float(np.max(vv)) for kk, vv in d.items()}
            for k, d in agg.items()}


def validity(records):
    problems = []
    seen = {(r["model"], r["filler"], r["length"]) for r in records}
    for m in MODELS:
        for f in ("R", "N"):
            for L in LENGTHS:
                if (m, f, L) not in seen:
                    problems.append(f"missing cell {m}/{f}/{L}")
    for r in records:
        vals = list(r["norm_trace"]) + [r["max_A2"]]
        if any((v is None) or (not math.isfinite(v)) for v in vals):
            problems.append(f"non-finite value in {r['model']}/{r['filler']}/{r['length']}/L{r['layer']}H{r['head']}")
            break
    return problems


def analyze(records, margins=None):
    rng = np.random.default_rng(SEED)
    out = {"validity_problems": validity(records), "models": {}}
    if out["validity_problems"]:
        out["verdict"] = "INVALID_INPUT"
        return out
    tab = head_table(records)

    # M1: expansive transition with the real keys
    a2 = np.array([d[("A2",)] for d in tab.values()])
    frac_exp = float((a2 > A2_EXPANSIVE).mean())
    out["M1"] = {"frac_heads_expansive": frac_exp, "max_A2": float(a2.max()),
                 "supported": frac_exp >= M1_MIN_FRAC_HEADS}

    ratio_med = {}
    for m in MODELS:
        rows = [(k, d) for k, d in tab.items() if k[0] == m]
        ratio_rn = np.array([d[("late", "R", L_MAX)] / d[("late", "N", L_MAX)] for _, d in rows])
        growth = np.array([d[("late", "R", L_MAX)] / d[("late", "R", L_MID)] for _, d in rows])
        ratio_rn_max = np.array([d[("maxnorm", "R", L_MAX)] / d[("maxnorm", "N", L_MAX)] for _, d in rows])
        ratio_med[m] = float(np.median(ratio_rn))
        res = {"n_heads": len(rows), "median_ratio_RN_24K": ratio_med[m],
               "median_growth_16K_24K": float(np.median(growth)),
               "median_ratio_RN_24K_max_descriptive": float(np.median(ratio_rn_max))}
        if m in GDP_MODELS:
            def col(name):
                return np.array([d.get((name, "R", L_MAX), np.nan) for _, d in rows])
            cos = np.clip(col("cos12_median"), -0.999999, 0.999999)
            inv_sin = 1.0 / np.sqrt(1.0 - cos ** 2)
            alpha = np.clip(col("alpha_mean"), 0.0, 0.999999)
            X = np.column_stack([np.log(inv_sin), np.log(1.0 / (1.0 - alpha)),
                                 np.log(col("v_norm_mean")), col("frac_beta_gt_1_9")])
            y = np.log(ratio_rn)
            ok = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
            X, y, g = X[ok], y[ok], growth[ok]
            names = ["log_inv_sin", "log_inv_1m_alpha", "log_v_norm", "frac_beta_gt_1_9"]
            coef = std_coefs(X, y)
            lo, hi = boot_ci(X, y, rng)
            rho = [spearman(X[:, j], y) for j in range(X.shape[1])]
            res["regression"] = {n: {"coef": c, "ci95": [a, b], "spearman": r}
                                 for n, c, a, b, r in zip(names, coef.tolist(), lo.tolist(), hi.tolist(), rho)}

            def pos(j):
                return bool(np.isfinite(lo[j]) and lo[j] > 0 and np.isfinite(rho[j]) and rho[j] >= RHO_MIN)
            med_g = float(np.median(g))
            res["M2_supported"] = bool(ratio_med[m] >= RATIO_RN_MIN and med_g <= PLATEAU_MAX and pos(0))
            res["M3_supported"] = bool(med_g >= GROWTH_MIN and pos(1))
            res["M4_supported"] = pos(2)
            res["M5_supported"] = bool(np.median(X[:, 3]) >= BETA2_FRAC_MIN and pos(3))

            # S: BF16 rounding loss (local replay at 24K, same inputs)
            dR, dN = col("delta_bf16"), np.array([d.get(("delta_bf16", "N", L_MAX), np.nan) for _, d in rows])
            norm_R = np.array([d[("late", "R", L_MAX)] for _, d in rows])
            okd = np.isfinite(dR) & np.isfinite(dN)
            if okd.sum() >= 3:
                diff = dR[okd] - dN[okd]
                boots = [np.median(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(N_BOOT)]
                lo_d = float(np.percentile(boots, 2.5))
                rho_d = spearman(dR[okd], norm_R[okd])
                res["S"] = {"median_delta_R_minus_N": float(np.median(diff)), "ci95_low": lo_d,
                            "spearman_delta_vs_norm": rho_d,
                            "supported": bool(lo_d > 0 and np.isfinite(rho_d) and rho_d >= RHO_MIN)}
            else:
                res["S"] = {"supported": False, "note": "no delta_bf16"}
        out["models"][m] = res

    v2 = out["models"]["gdp_v2"]
    out["anomaly_reproduced_le_24K"] = bool(
        ratio_med["gdp_v2"] >= RATIO_RN_MIN and ratio_med["gdp_v2"] >= RATIO_VS_GDN * ratio_med["gdn"])

    # Arms for E0b (pre-registered decision table)
    s_any = any(out["models"][m]["S"]["supported"] for m in GDP_MODELS)
    m2_any = any(out["models"][m]["M2_supported"] for m in GDP_MODELS)
    arms = ["fp32_state_accuracy_n200_32K (always: gdn, gdp_v1, gdp_v2; R and N)"]
    if s_any:
        arms.append("bf16_state_vs_fp32_state (v1, v2, gdn)")
    if m2_any:
        arms += ["norm_cap_p99N (v1, v2)", "ortho_k2_replay (v1, v2)"]
    if out["M1"]["supported"]:
        arms.append("M1: audit key normalization in the code before E0b (possible bug)")
    out["E0b_arms"] = arms
    out["verdict"] = "OK"
    if margins:
        cells = defaultdict(list)
        for r in margins:
            cells[(r["model"], r["filler"], r["precision"])].append(r["margin"])
        out["margins_descriptive_only"] = {"/".join(k): float(np.median(v)) for k, v in sorted(cells.items())}
    out["v2_summary"] = {k: v2.get(k) for k in ("M2_supported", "M3_supported", "M4_supported", "M5_supported")}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--heads", required=True)
    ap.add_argument("--margins")
    ap.add_argument("--out", default="e0a_verdict.json")
    a = ap.parse_args(argv)
    res = analyze(load_jsonl(a.heads), load_jsonl(a.margins) if a.margins else None)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: res.get(k) for k in ("verdict", "anomaly_reproduced_le_24K", "E0b_arms")},
                     indent=2, ensure_ascii=False))
    return 0 if res["verdict"] == "OK" else 2


if __name__ == "__main__":
    sys.exit(main())
