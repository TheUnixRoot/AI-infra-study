#!/usr/bin/env python
"""Experiment 1 evaluator (0 EUR, student-only, no mirror): compare alternative compact-PLE slot vectors in ONE pass over out/Qwen4-9B-v2-BF16.

Variants (all computed from the sweep statistics, only for the slots used by the held-out):
  V0_model        the table shipped in the v2 checkpoint (harness sanity: must reproduce the v2 PPL)
  V0b_top1_aug    top-1 vector under the augmented corpus (isolates the corpus effect)
  A_mean          S1 / sum_c
  B_l<L>          S1 / (sum_c + L)             Bayesian shrinkage to zero
  Bmu_l<L>        (S1 + L*mu_h) / (sum_c + L)  shrinkage to the per-head mean
  C_sharp         S2 / sum_c2
  D_t<T>_zero     top-1 if p1=max_c/sum_c >= T else 0
  D_t<T>_mean     top-1 if p1 >= T else A_mean
  exact           the teacher's exact vectors (upper bound)
Two measurements: (1) embedding level vs the exact teacher vectors (cosine, relative error, norm ratio), (2) held-out PPL / KLD / top-1 with
layer-by-layer fp32 compute (layer 0 is shared; only layer 1 consumes the PLE). Output: artifacts/exp1_ple_variants.json.

  python eval_ple_variants.py                       # needs .tmp/ple_stats_v2/final.npz
  python eval_ple_variants.py --dry-layers 3 --partial   # code-path check with a checkpoint (acc.npz) after >=16 shards
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_9b_local as E  # noqa: E402
import stream_stats_v2 as SS  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask  # noqa: E402

ROOT, TMP, ART, log = E.ROOT, E.TMP, E.ART, E.log
STATS = TMP / "ple_stats_v2"
V2 = ROOT / "out" / "Qwen4-9B-v2-BF16"
DT = torch.float32
PADDED, HD = 1185792, 128


class FixedEmb(torch.nn.Module):
    def __init__(self, emb):
        super().__init__()
        self.emb = emb

    def forward(self, input_ids, cache=None, **kw):
        return self.emb


def load_stats(partial: bool):
    if (STATS / "final.npz").is_file() and not partial:
        z = np.load(STATS / "final.npz")
        return {k: z[k] for k in z.files}
    if not partial:
        raise SystemExit("falta .tmp/ple_stats_v2/final.npz (el barrido no ha terminado); usa --partial solo para depurar")
    acc, plan = np.load(STATS / "acc.npz"), np.load(STATS / "plan2.npz")
    out = {k: acc[k] for k in ("S1", "S2", "T1")}
    out.update({k: plan[k] for k in ("sum_c", "sum_c2", "max_c", "n_offs", "n_primes")})
    nof, npr = out["n_offs"], out["n_primes"]
    out["mu_h"] = np.stack([out["S1"][nof[h]:nof[h] + npr[h]].astype(np.float64).sum(0) / max(out["sum_c"][nof[h]:nof[h] + npr[h]].sum(), 1.0)
                            for h in range(16)]).astype(np.float32)
    return out


def bf16r(a: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(torch.bfloat16).float().numpy()


def u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


def make_variants(st: dict, slots: np.ndarray, base_tbl: np.ndarray, lambdas, taus) -> dict[str, np.ndarray]:
    S1, S2 = st["S1"][slots].astype(np.float64), st["S2"][slots].astype(np.float64)
    sc, sc2, mx = st["sum_c"][slots][:, None], st["sum_c2"][slots][:, None], st["max_c"][slots][:, None]
    T1 = u16_to_f32(st["T1"][slots])
    nof = np.asarray(st["n_offs"]); head = np.searchsorted(nof, slots, side="right") - 1
    mu = st["mu_h"][head].astype(np.float64)
    p1 = mx / np.maximum(sc, 1e-9)
    mean = S1 / np.maximum(sc, 1e-9)
    V = {"V0_model": u16_to_f32(base_tbl[slots]), "V0b_top1_aug": T1, "A_mean": mean}
    for L in lambdas:
        V[f"B_l{L}"] = S1 / (sc + L)
    for L in lambdas[1:3]:
        V[f"Bmu_l{L}"] = (S1 + L * mu) / (sc + L)
    V["C_sharp"] = S2 / np.maximum(sc2, 1e-9)
    for t in taus:
        V[f"D_t{t}_zero"] = np.where(p1 >= t, T1, 0.0)
        V[f"D_t{t}_mean"] = np.where(p1 >= t, T1, mean)
    return {k: bf16r(v) for k, v in V.items()}, p1[:, 0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--dry-layers", type=int, default=0)
    ap.add_argument("--norm-set", action="store_true", help="evaluate only the 5 norm-restored variants (+ V0_model sanity)")
    ap.add_argument("--lambdas", type=float, nargs="+", default=[8, 32, 128, 512])
    ap.add_argument("--taus", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ART / "exp1_ple_variants.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    lambdas = [int(x) if float(x).is_integer() else x for x in a.lambdas]
    st = load_stats(a.partial)
    mini = torch.load(SS.MINI, weights_only=False)
    rows_sorted, vectors = mini["orig_rows"].numpy(), mini["vectors"]
    comp = mini["eval_compact_ids"].numpy()                                      # [16,256,16] compact slot per token-head
    ev_ids = mini["eval_input_ids"].long()
    NC, T, _ = comp.shape
    ev_doms = [c["domain"] for c in json.loads((ART / "eval_heldout_meta.json").read_text(encoding="utf-8"))["chunks"]] + ["en"] * 8
    slots = np.unique(comp)
    base_tbl = np.fromfile(TMP / "ple_compact_v2_bf16.bin", dtype=np.uint16).reshape(PADDED, HD)
    V, p1 = make_variants(st, slots, base_tbl, lambdas, a.taus)
    if a.norm_set:
        # norm-restored variants: every row rescaled to f x ||top1 vector of the same slot|| (direction untouched)
        T1n = np.linalg.norm(V["V0b_top1_aug"].astype(np.float64), axis=1, keepdims=True)

        def rescale(v, f):
            return bf16r(v.astype(np.float64) * (f * T1n / np.maximum(np.linalg.norm(v.astype(np.float64), axis=1, keepdims=True), 1e-9)))
        V = {"V0_model": V["V0_model"],
             "A_mean_norm100": rescale(V["A_mean"], 1.0), "A_mean_norm085": rescale(V["A_mean"], 0.85),
             "Bmu_l32_norm100": rescale(V["Bmu_l32"], 1.0), "C_sharp_norm100": rescale(V["C_sharp"], 1.0),
             "D_t0.5_mean_norm100": rescale(V["D_t0.5_mean"], 1.0)}
    tp = mini["eval_teacher_ids"].numpy()
    exact = vectors[torch.from_numpy(np.searchsorted(rows_sorted, tp).reshape(-1))].float().numpy().reshape(NC, T, 16, HD)
    log(f"variantes: {list(V)} + exact | slots del held-out: {len(slots):,}")

    idx = np.searchsorted(slots, comp)                                           # [16,256,16] -> row in the per-variant array
    embs = {k: torch.from_numpy(v[idx].reshape(NC, T, 16 * HD)).float() for k, v in V.items()}
    if not a.norm_set:
        embs["exact"] = torch.from_numpy(exact.reshape(NC, T, 16 * HD)).float()

    # ---- (1) embedding-level diagnostics vs the exact teacher vectors
    diag = {}
    ex = exact.reshape(-1, HD)
    en = np.linalg.norm(ex, axis=1) + 1e-9
    for k, v in V.items():
        vv = v[idx].reshape(-1, HD)
        cos = (vv * ex).sum(1) / ((np.linalg.norm(vv, axis=1) + 1e-9) * en)
        bi = (np.arange(len(vv)) % 16) < 8
        diag[k] = {"cos_mean": round(float(cos.mean()), 4), "cos_bigram": round(float(cos[bi].mean()), 4), "cos_trigram": round(float(cos[~bi].mean()), 4),
                   "rel_err": round(float((np.linalg.norm(vv - ex, axis=1) / en).mean()), 4),
                   "norm_ratio": round(float((np.linalg.norm(vv, axis=1) / en).mean()), 4)}
    log("embedding-level vs exacto:")
    for k, d in diag.items():
        log(f"  {k:14s} cos={d['cos_mean']:.3f} (bi {d['cos_bigram']:.3f} / tri {d['cos_trigram']:.3f}) relerr={d['rel_err']:.3f} |v|/|exact|={d['norm_ratio']:.3f}")

    # ---- (2) student forward, layer by layer, all variants in one pass
    ck, cfg = E.Ckpt(V2), E.load_cfg(V2)
    ctx = E.Ctx(ck, cfg, DT, 0, need_head=False)
    emb0 = ctx.embed[ev_ids].to(DT)
    pe = ctx.rot(emb0, torch.arange(T).view(1, 1, -1).expand(3, NC, -1))
    mk = {"config": cfg, "inputs_embeds": emb0, "attention_mask": None, "cache": None}
    im, lm = create_compression_mask(**mk), create_recurrent_attention_mask(**mk)
    names = list(embs)
    x0 = emb0.repeat(1, 1, cfg.hc_count)
    X = None
    t_all = time.perf_counter()
    with torch.no_grad():
        for l in range(a.dry_layers or cfg.num_hidden_layers):
            t0 = time.perf_counter()
            lay = E.build_layer(ck, cfg, l, DT)
            kw = dict(position_embeddings=pe, attention_mask=im, conv_mask=lm, ple_input_ids=ev_ids)
            if l == 0:
                x0 = lay(x0, **kw)
            else:
                if X is None:
                    X = {k: x0.clone() for k in names}
                orig = lay.ple.ple_embedding if lay.ple is not None else None
                for k in names:
                    if l == 1:
                        lay.ple.ple_embedding = orig if k == "V0_model" else FixedEmb(embs[k])
                    X[k] = lay(X[k], **kw)
                if l == 1:
                    lay.ple.ple_embedding = orig
            del lay; gc.collect()
            log(f"L{l:02d} {time.perf_counter() - t0:.0f}s")
    if a.dry_layers:
        log(f"DRY-RUN OK ({a.dry_layers} capas)")
        return 0
    log(f"capas en {time.perf_counter() - t_all:.0f}s")

    mixer = E._new(SS.Qwen4MoeTextGatedResidual, cfg, use_combine=False)
    mixer.load_state_dict({k: ck.get("model.hyper_connection_mixer." + k) for k in mixer.state_dict()}, strict=True)
    mixer = mixer.eval().requires_grad_(False).float()
    W = ck.get("lm_head.weight").float()
    Ht = torch.from_numpy(np.load(ART / "eval_H_teacher_v2.npy"))
    H = {k: mixer(x) for k, x in X.items()}
    del X; gc.collect()
    nll = {k: torch.zeros(NC, T - 1) for k in names}; kld = {k: torch.zeros(NC, T - 1) for k in names}; s1 = {k: torch.zeros(NC, T - 1) for k in names}
    with torch.no_grad():
        for i in range(NC):
            for b in range(0, T - 1, 64):
                e = min(b + 64, T - 1)
                tgt = ev_ids[i, b + 1:e + 1].unsqueeze(1)
                lt = torch.log_softmax(Ht[i, b:e] @ W.T, -1); pt, t1 = lt.exp(), lt.argmax(-1)
                for k in names:
                    ls = torch.log_softmax(H[k][i, b:e] @ W.T, -1)
                    nll[k][i, b:e] = -ls.gather(1, tgt).squeeze(1)
                    kld[k][i, b:e] = (pt * (lt - ls)).sum(-1)
                    s1[k][i, b:e] = (ls.argmax(-1) == t1).float()
    groups = {"base8": list(range(8)), "all16": list(range(NC)), "en_extra": list(range(8, 16))}
    for d in ("en", "es", "code", "think"):
        groups[d] = [i for i in range(8) if ev_doms[i] == d]
    teacher = json.loads((ART / "teacher_eval_v2.json").read_text(encoding="utf-8"))
    tn = np.load(ART / "eval_nll_teacher_v2.npy")
    tb8 = math.exp(float(tn[list(range(8))].mean()))
    res = {"teacher_base8": round(tb8, 3), "variants": {}, "gate_base8_max": round(2.5 * tb8, 2)}
    for k in names:
        ppl = {g: round(math.exp(float(nll[k][idx_].mean())), 3) for g, idx_ in groups.items()}
        res["variants"][k] = {"ppl": ppl, "ratio_base8": round(ppl["base8"] / tb8, 3), "kld": round(float(kld[k].mean()), 4),
                              "top1_pct": round(100 * float(s1[k].mean()), 2), "emb": diag.get(k)}
    args_ = {"lambdas": lambdas, "taus": a.taus}
    res["args"] = args_
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"{'variante':14s} {'base8':>7} {'all16':>7} {'en':>7} {'es':>7} {'code':>6} {'think':>6} {'ratio':>6} {'KLD':>6} {'top1%':>6}")
    for k, v in sorted(res["variants"].items(), key=lambda kv: kv[1]["ppl"]["base8"]):
        p = v["ppl"]
        log(f"{k:14s} {p['base8']:7.2f} {p['all16']:7.2f} {p['en']:7.1f} {p['es']:7.1f} {p['code']:6.1f} {p['think']:6.1f} {v['ratio_base8']:6.2f} {v['kld']:6.3f} {v['top1_pct']:6.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
