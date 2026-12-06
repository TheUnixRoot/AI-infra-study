#!/usr/bin/env python
"""E1 (offline, 0 EUR): compare expert-selection criteria from the Phase A statistics. No weights, no network.

Criteria (48 of 256 experts per layer):
  C0   summed full-softmax router mass                       (v1 criterion, control)
  C1   top-8 hit count
  C2   sum of gate weights of the top-8 (official post-renormalisation weights)
  C3a  REAP mean  = mean over routed tokens of g*||f||_2     (Cerebras REAP, arXiv 2510.13999)
  C3b  REAP total = sum  over routed tokens of g*||f||_2
  C4a  domain-balanced hits (each domain's top-8 usage normalised to 1, then summed)
  C4b  max-min greedy: maximise the worst-domain retained fraction of top-8 hits

Metrics: retention of the TEACHER's top-8 activations on the held-out routing (per domain, never used for selection) and
leave-one-domain-out retention on the calibration statistics. Writes artifacts/e1_v2.json and the per-criterion keep sets
to stats_v2/keep_<criterion>.json (consumed by E2 and the writer).

  python e1_select_v2.py            # reads stats_v2/layer_*.npz
  python e1_select_v2.py --selftest # fabricated statistics, checks the code path
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ART = ROOT / "artifacts"
STAT = ROOT / "stats_v2"
DOMS = ["en", "es", "code", "think", "chat"]
K = 48


def load(stat_dir: Path):
    files = sorted(stat_dir.glob("layer_[0-9][0-9].npz"))
    z = [np.load(f) for f in files]
    S = {k: np.stack([a[k] for a in z]) for k in ("hits", "gsum", "reap", "fnorm", "mass", "tokens")}
    S["eval_top8"] = np.stack([a["eval_top8"] for a in z])  # [L,16,256,8]
    return S


def top(v: np.ndarray, k: int = K) -> np.ndarray:
    return np.sort(np.argsort(-v, kind="stable")[:k])


def greedy_maxmin(hd: np.ndarray, k: int = K) -> np.ndarray:
    """hd: [D,E] hits per domain. Pick experts maximising min_d retained fraction (ties: mean)."""
    frac = hd / np.maximum(hd.sum(1, keepdims=True), 1)
    chosen, acc = [], np.zeros(frac.shape[0])
    avail = np.ones(frac.shape[1], bool)
    for _ in range(k):
        cand = acc[:, None] + frac                  # [D,E]
        score = cand.min(0) * 1e3 + cand.mean(0)
        score[~avail] = -1
        e = int(np.argmax(score)); chosen.append(e); acc = cand[:, e]; avail[e] = False
    return np.sort(np.asarray(chosen))


def scores(S, l: int, doms: list[int]) -> dict[str, np.ndarray]:
    h, g, r, m = S["hits"][l][doms], S["gsum"][l][doms], S["reap"][l][doms], S["mass"][l][doms]
    hs, rs = h.sum(0), r.sum(0)
    return {
        "C0": m.sum(0),
        "C1": hs,
        "C2": g.sum(0),
        "C3a": np.where(hs > 0, rs / np.maximum(hs, 1), 0.0),
        "C3b": rs,
        "C4a": (h / np.maximum(h.sum(1, keepdims=True), 1)).sum(0),
    }


def select_all(S, l: int, doms: list[int]) -> dict[str, np.ndarray]:
    sc = scores(S, l, doms)
    keep = {k: top(v) for k, v in sc.items()}
    keep["C4b"] = greedy_maxmin(S["hits"][l][doms])
    return keep


def run(stat_dir: Path, ev_doms: list[str], out_json: Path | None, keep_dir: Path | None) -> dict:
    S = load(stat_dir)
    L = S["hits"].shape[0]
    crits = ["C0", "C1", "C2", "C3a", "C3b", "C4a", "C4b"]
    present = [i for i, d in enumerate(DOMS) if S["tokens"][0][i] > 0]
    ev_groups = {}
    for j, d in enumerate(ev_doms):
        ev_groups.setdefault(d, []).append(j)
    ev_groups["en_extra"] = list(range(8, 16))
    ev_groups["all16"] = list(range(len(ev_doms)))
    res = {c: {"held_out": {g: [] for g in ev_groups}, "lodo": {DOMS[d]: [] for d in present}, "overlap_C0": []} for c in crits}
    keeps = {c: [] for c in crits}
    for l in range(L):
        full = select_all(S, l, present)
        t8 = S["eval_top8"][l]                      # [16,T,8]
        for c in crits:
            keep = full[c]; keeps[c].append([int(x) for x in keep])
            inset = np.zeros(256, bool); inset[keep] = True
            hit = inset[t8.astype(np.int64)].mean(axis=(1, 2))       # [16] retained fraction per chunk
            for g, idx in ev_groups.items():
                res[c]["held_out"][g].append(float(hit[idx].mean()))
            res[c]["overlap_C0"].append(len(set(keep) & set(full["C0"])) / K)
        for d in present:                                    # leave-one-domain-out on calibration hits
            rest = [x for x in present if x != d]
            if not rest:
                continue
            sel = select_all(S, l, rest)
            hd = S["hits"][l][d]
            for c in crits:
                res[c]["lodo"][DOMS[d]].append(float(hd[sel[c]].sum() / max(hd.sum(), 1)))
    summary = {}
    for c in crits:
        ho = {g: round(100 * float(np.mean(v)), 2) for g, v in res[c]["held_out"].items()}
        lo = {d: round(100 * float(np.mean(v)), 2) for d, v in res[c]["lodo"].items()}
        summary[c] = {"held_out_top8_retained_pct": ho, "lodo_top8_retained_pct": lo,
                      "lodo_min_pct": min(lo.values()) if lo else None, "lodo_mean_pct": round(float(np.mean(list(lo.values()))), 2) if lo else None,
                      "overlap_with_C0_pct": round(100 * float(np.mean(res[c]["overlap_C0"])), 1)}
    out = {"layers": L, "criteria": summary, "domains_calib": [DOMS[d] for d in present], "eval_domains": ev_doms}
    if out_json:
        out_json.write_text(json.dumps(out, indent=1), encoding="utf-8")
    if keep_dir:
        for c in crits:
            (keep_dir / f"keep_{c}.json").write_text(json.dumps({"criterion": c, "k": K, "layers": keeps[c]}), encoding="utf-8")
    return out


def show(out: dict) -> None:
    g = list(next(iter(out["criteria"].values()))["held_out_top8_retained_pct"].keys())
    print(f"{'crit':>5} | " + " ".join(f"{x:>8}" for x in g) + f" | {'LODO min':>8} {'LODO med':>8} | {'solape C0':>9}")
    for c, v in out["criteria"].items():
        print(f"{c:>5} | " + " ".join(f"{v['held_out_top8_retained_pct'][x]:8.2f}" for x in g) +
              f" | {v['lodo_min_pct']:8.2f} {v['lodo_mean_pct']:8.2f} | {v['overlap_with_C0_pct']:8.1f}%")


def selftest() -> int:
    rng = np.random.default_rng(0)
    d = Path(tempfile.mkdtemp(prefix="e1_selftest_", dir=str(ROOT / ".tmp")))
    pop = rng.dirichlet(np.ones(256) * 0.3, size=len(DOMS))
    for l in range(3):
        hits = np.stack([rng.multinomial(20000 * 8, pop[i]) for i in range(len(DOMS))]).astype(float)
        reap = hits * rng.uniform(0.5, 2.0, size=(1, 256))
        mass = np.stack([rng.multinomial(20000, np.ones(256) / 256) for _ in DOMS]).astype(float)
        t8 = np.stack([rng.choice(256, size=(256, 8), p=pop[0]) for _ in range(16)]).astype(np.int16)
        np.savez(d / f"layer_{l:02d}.npz", hits=hits, gsum=hits / 8, reap=reap, fnorm=hits, mass=mass,
                 tokens=np.full(len(DOMS), 20000.0), eval_top8=t8)
    out = run(d, ["en", "es", "code", "think", "en", "en", "es", "code"] + ["en"] * 8, None, None)
    show(out)
    c1, c0 = out["criteria"]["C1"], out["criteria"]["C0"]
    ok = c1["held_out_top8_retained_pct"]["en"] > c0["held_out_top8_retained_pct"]["en"] and c1["lodo_mean_pct"] > 0
    print("SELFTEST-E1", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--stats-dir", type=Path, default=STAT)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    hm = json.loads((ART / "eval_heldout_meta.json").read_text(encoding="utf-8"))["chunks"]
    ev_doms = [c["domain"] for c in hm] + ["en"] * 8
    out = run(a.stats_dir, ev_doms, ART / "e1_v2.json", a.stats_dir)
    show(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
