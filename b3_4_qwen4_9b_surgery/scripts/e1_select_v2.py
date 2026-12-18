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
  C5   (B3.5) REAP normalised per layer and domain + alpha*backbone, with the backbone top-8 (by hits) always kept.
       Only when the stats carry a `clean_syntax_backbone` domain; implementation in b3_5_qwen4_ladder/ladder/select_c5.py

Metrics: retention of the TEACHER's top-8 activations on the held-out routing (per domain, never used for selection) and
leave-one-domain-out retention on the calibration statistics. Writes artifacts/e1_v2.json and the per-criterion keep sets
to stats_v2/keep_<criterion>.json (consumed by E2 and the writer).

  python e1_select_v2.py            # reads stats_v2/layer_*.npz
  python e1_select_v2.py --selftest # fabricated statistics, checks the code path
  python e1_select_v2.py --k 128 --alpha 0.15 --stats-dir <dir>   # B3.5 (K variable, C5)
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
K = 48                        # b3_4; --k lo cambia (B3.5: 128/144/96/80)
BACKBONE = "clean_syntax_backbone"
ALPHA = 0.15
sys.path.insert(0, str(ROOT.parent / "b3_5_qwen4_ladder"))


def load(stat_dir: Path):
    files = sorted(stat_dir.glob("layer_[0-9][0-9].npz"))
    z = [np.load(f) for f in files]
    S = {k: np.stack([a[k] for a in z]) for k in ("hits", "gsum", "reap", "fnorm", "mass", "tokens")}
    S["eval_top8"] = np.stack([a["eval_top8"] for a in z])  # [L,16,256,8]
    S["domains"] = [str(x) for x in z[0]["domains"]] if "domains" in z[0].files else list(DOMS)
    return S


def top(v: np.ndarray, k: int | None = None) -> np.ndarray:
    return np.sort(np.argsort(-v, kind="stable")[:K if k is None else k])


def greedy_maxmin(hd: np.ndarray, k: int | None = None) -> np.ndarray:
    """hd: [D,E] hits per domain. Pick experts maximising min_d retained fraction (ties: mean)."""
    k = K if k is None else k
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
    bb = S["domains"].index(BACKBONE) if BACKBONE in S["domains"] else None
    if bb is not None:
        from ladder.select_c5 import select_c5
        dd = [d for d in doms if d != bb]
        keep["C5"] = select_c5(S["reap"][l][dd], S["reap"][l][bb], S["hits"][l][bb], K, alpha=ALPHA)
    return keep


def run(stat_dir: Path, ev_doms: list[str], out_json: Path | None, keep_dir: Path | None, en_extra: bool = True) -> dict:
    S = load(stat_dir)
    L = S["hits"].shape[0]
    doms_all = S["domains"]
    present = [i for i, d in enumerate(doms_all) if S["tokens"][0][i] > 0]
    crits = ["C0", "C1", "C2", "C3a", "C3b", "C4a", "C4b"] + (["C5"] if BACKBONE in doms_all else [])
    ev_groups = {}
    for j, d in enumerate(ev_doms):
        ev_groups.setdefault(d, []).append(j)
    if en_extra:                                                    # hold-out de b3_4 (8 base + 8 EN extra)
        ev_groups["en_extra"] = list(range(8, 16))
    ev_groups["all16"] = list(range(len(ev_doms)))
    res = {c: {"held_out": {g: [] for g in ev_groups}, "lodo": {doms_all[d]: [] for d in present}, "overlap_C0": []} for c in crits}
    keeps = {c: [] for c in crits}
    for l in range(L):
        full = select_all(S, l, present)
        t8 = S["eval_top8"][l]                      # [16,T,8]
        for c in crits:
            keep = full[c]; keeps[c].append([int(x) for x in keep])
            inset = np.zeros(S["hits"].shape[-1], bool); inset[keep] = True
            hit = inset[t8.astype(np.int64)].mean(axis=(1, 2))       # [16] retained fraction per chunk
            for g, idx in ev_groups.items():
                res[c]["held_out"][g].append(float(hit[idx].mean()))
            res[c]["overlap_C0"].append(len(set(keep) & set(full["C0"])) / K)
        for d in present:                                    # leave-one-domain-out on calibration hits
            rest = [x for x in present if x != d]
            if not rest or (BACKBONE in doms_all and rest == [doms_all.index(BACKBONE)]):
                continue
            sel = select_all(S, l, rest)
            hd = S["hits"][l][d]
            for c in crits:
                res[c]["lodo"][doms_all[d]].append(float(hd[sel[c]].sum() / max(hd.sum(), 1)))
    summary = {}
    for c in crits:
        ho = {g: round(100 * float(np.mean(v)), 2) for g, v in res[c]["held_out"].items()}
        lo = {d: round(100 * float(np.mean(v)), 2) for d, v in res[c]["lodo"].items()}
        summary[c] = {"held_out_top8_retained_pct": ho, "lodo_top8_retained_pct": lo,
                      "lodo_min_pct": min(lo.values()) if lo else None, "lodo_mean_pct": round(float(np.mean(list(lo.values()))), 2) if lo else None,
                      "overlap_with_C0_pct": round(100 * float(np.mean(res[c]["overlap_C0"])), 1)}
    out = {"layers": L, "criteria": summary, "domains_calib": [doms_all[d] for d in present], "eval_domains": ev_doms}
    if K != 48 or "C5" in crits:
        out.update(k=K, alpha_c5=ALPHA if "C5" in crits else None)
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
    return (0 if ok else 1) | selftest_c5(rng)


def selftest_c5(rng) -> int:
    """B3.5: 8 dominios + backbone, K=128. C5 aparece, guarda K expertos y siempre protege los top-8 del backbone."""
    global K
    doms = ["NUTRICION", "DEPORTE", "SALUD", "FINANZAS", "LEGAL", "CODIFICACION", "CIENCIA", "ESCRITURA", BACKBONE]
    d = Path(tempfile.mkdtemp(prefix="e1_selftest_c5_", dir=str(ROOT / ".tmp")))
    pop = rng.dirichlet(np.ones(256) * 0.3, size=len(doms))
    for l in range(2):
        hits = np.stack([rng.multinomial(20000 * 8, pop[i]) for i in range(len(doms))]).astype(float)
        reap = hits * rng.uniform(0.5, 2.0, size=(1, 256))
        reap[:-1] *= rng.uniform(1, 50, size=(len(doms) - 1, 1))    # escalas por dominio muy distintas
        t8 = np.stack([rng.choice(256, size=(256, 8), p=pop[0]) for _ in range(16)]).astype(np.int16)
        np.savez(d / f"layer_{l:02d}.npz", hits=hits, gsum=hits / 8, reap=reap, fnorm=hits, mass=hits / 8,
                 tokens=np.full(len(doms), 20000.0), eval_top8=t8, domains=np.asarray(doms))
    k0, K = K, 128
    try:
        out = run(d, ["en"] * 16, None, d)
    finally:
        K = k0
    keep = json.loads((d / "keep_C5.json").read_text(encoding="utf-8"))
    bb_top8_ok = all(set(np.argsort(-np.load(d / f"layer_{l:02d}.npz")["hits"][-1], kind="stable")[:8].tolist())
                     <= set(keep["layers"][l]) for l in range(2))
    ok = "C5" in out["criteria"] and keep["k"] == 128 and all(len(x) == 128 for x in keep["layers"]) and bb_top8_ok
    print("SELFTEST-E1-C5", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    global K, ALPHA
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--stats-dir", type=Path, default=STAT)
    ap.add_argument("--k", type=int, default=K, help="expertos por capa (b3_4 = 48)")
    ap.add_argument("--alpha", type=float, default=ALPHA, help="peso del backbone en C5 (B3.5: 0,15 o 0,25)")
    ap.add_argument("--eval-meta", type=Path, default=None, help="eval_meta.json de B3.5 (dominio.idioma por trozo)")
    ap.add_argument("--keep-dir", type=Path, default=None, help="dónde escribir keep_<criterio>.json (por defecto, --stats-dir)")
    ap.add_argument("--out", type=Path, default=None, help="por defecto artifacts/e1_v2.json (K=48) o e1_v2_k{K}.json")
    a = ap.parse_args()
    K, ALPHA = a.k, a.alpha
    if a.selftest:
        return selftest()
    if a.eval_meta:
        ev_doms = [f"{c['domain']}.{c['lang']}" for c in json.loads(a.eval_meta.read_text(encoding="utf-8"))["chunks"]]
    else:
        hm = json.loads((ART / "eval_heldout_meta.json").read_text(encoding="utf-8"))["chunks"]
        ev_doms = [c["domain"] for c in hm] + ["en"] * 8
    out_f = a.out or ART / ("e1_v2.json" if K == 48 else f"e1_v2_k{K}.json")
    out = run(a.stats_dir, ev_doms, out_f, a.keep_dir or a.stats_dir, en_extra=a.eval_meta is None)
    show(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
