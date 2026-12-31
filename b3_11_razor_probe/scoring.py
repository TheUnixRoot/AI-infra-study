"""Expert scoring on the routed experts only, plus the Gram-matrix tools used for local diagnostics.

The token quantities are the ones of nick7nlp/Razor (razor/collect.py) for normalised top-k routing:
  reap    w_i ||f_i||                                  (mean, sum or RMS over the tokens routed to i)
  rcsloo  w_i ||f_i - c|| / (1 - w_i)                  (RMS)
  razor   ||w_i r_i - w_r r_r|| / (1 - w_i + w_r)      (RMS = the paper; sum = ManniX-ITA's choice)
with r = f - c, c the teacher's routed mixture and r the rank-(k+1) expert.
Computing them only where an expert is routed (or promoted) costs 9 experts per token instead of 512;
Tokens where one expert takes more than 0.999 of the gate are redone in float64, as the official
collector does (the float32 closed form loses the small differences there).
validate.py checks the result against the official SaliencyCollector.
"""
from __future__ import annotations

import torch

E, K = 256, 8
EPS = 1e-6
STABLE_GATE = 0.999
FIELDS = ("count", "reap", "reap2", "loo2", "razor", "razor2", "gate", "dominated")


def new_stats(groups: int = 2) -> dict:
    return {f: torch.zeros(groups, E, dtype=torch.float64) for f in FIELDS}


def route(x: torch.Tensor, gate: torch.Tensor, allowed: torch.Tensor | None = None):
    """Ranked top-9 experts and their probabilities. allowed: [N, E] bool or [E] bool."""
    logits = (x @ gate.T).float()
    if allowed is not None:
        logits = logits.masked_fill(~allowed, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    val, idx = torch.topk(probs, K + 1, dim=-1)
    return val, idx


def expert_out(x: torch.Tensor, gu: torch.Tensor, dn: torch.Tensor, act) -> torch.Tensor:
    g, u = (x @ gu.T).chunk(2, dim=-1)
    return (act(g) * u) @ dn.T


def score_block(x, gate, gate_up, down, act, stats, group, allowed=None):
    """Routed mixture of a token block, accumulating the statistics of every criterion."""
    n, h = x.shape
    val, idx = route(x, gate, allowed)
    f = torch.zeros(n, K + 1, h, dtype=x.dtype)
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=gate.shape[0]).tolist()
    start = 0
    for e, c in enumerate(counts):
        if not c:
            continue
        pos = order[start:start + c]
        start += c
        rows, slots = pos // (K + 1), pos % (K + 1)
        f[rows, slots] = expert_out(x[rows], gate_up[e], down[e], act)
    denom = val[:, :K].sum(-1, keepdim=True)
    w = val[:, :K] / denom
    wr = (val[:, K:] / denom)                                  # [n, 1]
    c = (w.unsqueeze(-1) * f[:, :K]).sum(1)
    res = f - c.unsqueeze(1)
    fnorm = f[:, :K].float().norm(dim=-1)
    rnorm = res[:, :K].float().norm(dim=-1)
    reap = w * fnorm
    loo = w * rnorm / (1 - w).clamp_min(EPS)
    shift = w.unsqueeze(-1) * res[:, :K] - (wr.unsqueeze(-1) * res[:, K:])
    razor = shift.float().norm(dim=-1) / (1 - w + wr).clamp_min(EPS)
    dom = torch.where(w.max(-1).values > STABLE_GATE)[0]
    if dom.numel():
        logits = (x[dom] @ gate.T).double()
        if allowed is not None:
            logits = logits.masked_fill(~allowed, float("-inf"))
        loo[dom], razor[dom] = stable_deletions(logits.gather(1, idx[dom]), f[dom])
        stats["dominated"][group] += torch.bincount(idx[dom, w[dom].argmax(-1)], minlength=E).double()
    ids = idx[:, :K].reshape(-1)
    g = stats["count"][group]
    g += torch.bincount(ids, minlength=E).double()
    for name, v in (("reap", reap), ("reap2", reap.double() ** 2), ("loo2", loo.double() ** 2),
                    ("razor", razor), ("razor2", razor.double() ** 2), ("gate", w)):
        stats[name][group] += torch.bincount(ids, weights=v.reshape(-1).double(), minlength=E)
    return c


def stable_deletions(logs: torch.Tensor, f: torch.Tensor):
    """loo and razor of each of the top-8 slots from the 9 router logits [n, 9] and outputs [n, 9, H]."""
    f = f.double()
    before = (logs[:, :K].softmax(-1)[..., None] * f[:, :K]).sum(1)
    loo = torch.empty(logs.shape[0], K, dtype=torch.float64)
    razor = torch.empty_like(loo)
    for i in range(K):
        cut = logs.clone()
        cut[:, i] = float("-inf")
        loo[:, i] = (before - (cut[:, :K].softmax(-1)[..., None] * f[:, :K]).sum(1)).norm(dim=-1)
        razor[:, i] = (before - (cut.softmax(-1)[..., None] * f).sum(1)).norm(dim=-1)
    return loo.float(), razor.float()


def criteria(stats: dict, groups=(0, 1)) -> dict[str, torch.Tensor]:
    s = {k: v[list(groups)].sum(0) for k, v in stats.items()}
    n = s["count"].clamp_min(1)
    return {
        "reapsum": s["reap"],                         # the user's v2 rule (REAP-total)
        "reapmean": s["reap"] / n,                    # REAP as in the RAZOR paper
        "reaprms": (s["reap2"] / n).sqrt(),           # REAP quantity with RAZOR's aggregation
        "razor": (s["razor2"] / n).sqrt(),            # RAZOR: RCS-Refill, conditional RMS
        "razorsum": s["razor"],                       # summed refill damage (ManniX-ITA)
        "rcsloo": (s["loo2"] / n).sqrt(),
        "freq": s["count"],
    }


def top(score: torch.Tensor, k: int) -> torch.Tensor:
    return torch.argsort(score, descending=True, stable=True)[:k].sort().values


def mask_of(keep: torch.Tensor) -> torch.Tensor:
    m = torch.zeros(E, dtype=torch.bool)
    m[keep] = True
    return m


# ------------------------------------------------------------------ Gram tools (local diagnostics)
def all_expert_gram(x, gate, gate_up, down, act, chunk: int = 64):
    """G[t, i, j] = f_i(x_t) . f_j(x_t) for all 256 experts, and router probabilities p[t, i]."""
    grams = []
    for c0 in range(0, x.shape[0], chunk):
        xc = x[c0:c0 + chunk]
        parts = []
        for e0 in range(0, E, 32):
            g, u = (xc.unsqueeze(0) @ gate_up[e0:e0 + 32].transpose(1, 2)).chunk(2, dim=-1)
            parts.append((act(g) * u) @ down[e0:e0 + 32].transpose(1, 2))
        f = torch.cat(parts, 0).transpose(0, 1)        # [t, E, H]
        grams.append(f @ f.transpose(1, 2))
    p = torch.softmax((x @ gate.T).float(), dim=-1)
    return torch.cat(grams, 0).float(), p


def teacher_target(G, p):
    """Weights of the teacher mixture and h[t, e] = f_e . c*, cc[t] = |c*|^2."""
    val, idx = p.topk(K, dim=-1)
    w = torch.zeros_like(p).scatter_(1, idx, val / val.sum(-1, keepdim=True))
    h = torch.einsum("tij,tj->ti", G, w)
    return w, h, (h * w).sum(-1)


def local_error(G, p, h, cc, allowed: torch.Tensor) -> float:
    """Mean over tokens of ||c_subset - c*||^2 / ||c*||^2 with deployed top-8 routing over `allowed`."""
    q = p.masked_fill(~allowed, 0.0)
    val, idx = q.topk(K, dim=-1)
    w = torch.zeros_like(p).scatter_(1, idx, val / val.sum(-1, keepdim=True))
    sq = torch.einsum("ti,tij,tj->t", w, G, w)
    return float(((sq - 2 * (w * h).sum(-1) + cc) / cc.clamp_min(1e-12)).mean())


def greedy(G, p, h, cc, k: int) -> torch.Tensor:
    """Forward greedy selection of k experts minimising the layer's own output error (oracle-like:
    it sees the teacher output, which no published criterion does)."""
    n = p.shape[0]
    rows = torch.arange(n)
    top_p = torch.zeros(n, K)
    top_i = torch.zeros(n, K, dtype=torch.long)
    z, ss, sc = torch.zeros(n), torch.zeros(n), torch.zeros(n)
    gs = torch.zeros(n, E)
    diag = G.diagonal(dim1=1, dim2=2)
    chosen = torch.zeros(E, dtype=torch.bool)
    inv = 1.0 / cc.clamp_min(1e-12)
    for _ in range(k):
        pmin, slot = top_p.min(dim=1)                  # empty slots have p = 0
        imin = top_i[rows, slot]
        a_fe = gs - pmin[:, None] * G[rows, imin]
        a_sq = ss - 2 * pmin * gs[rows, imin] + pmin ** 2 * diag[rows, imin]
        a_c = sc - pmin * h[rows, imin]
        z_new = (z - pmin).clamp_min(0)[:, None] + p
        num = a_sq[:, None] + 2 * p * a_fe + p ** 2 * diag
        err_new = (num / (z_new ** 2).clamp_min(1e-20) - 2 * (a_c[:, None] + p * h) / z_new.clamp_min(1e-10)
                   + cc[:, None]) * inv[:, None]
        cur = torch.where(z > 0, (ss / (z ** 2).clamp_min(1e-20) - 2 * sc / z.clamp_min(1e-10) + cc) * inv,
                          torch.ones(n))
        enters = p > pmin[:, None]
        total = torch.where(enters, err_new, cur[:, None]).sum(0)
        total[chosen] = float("inf")
        e = int(total.argmin())
        chosen[e] = True
        t = torch.where(p[:, e] > pmin)[0]
        if t.numel():
            s, old, po, pe = slot[t], imin[t], pmin[t], p[t, e]
            new_ss = (ss[t] - 2 * po * gs[t, old] + po ** 2 * diag[t, old]
                      + 2 * pe * (gs[t, e] - po * G[t, old, e]) + pe ** 2 * diag[t, e])
            sc[t] += pe * h[t, e] - po * h[t, old]
            gs[t] += pe[:, None] * G[t, e] - po[:, None] * G[t, old]
            ss[t] = new_ss
            z[t] += pe - po
            top_p[t, s] = pe
            top_i[t, s] = e
    return torch.where(chosen)[0]


def orthogonality(G) -> dict:
    """Cosine between the outputs of different experts on the same token."""
    nrm = G.diagonal(dim1=1, dim2=2).clamp_min(1e-20).sqrt()
    cos = G / (nrm[:, :, None] * nrm[:, None, :])
    cos.diagonal(dim1=1, dim2=2).zero_()
    return {"mean_cos": float(cos.sum((1, 2)).mean() / (E * (E - 1))),
            "mean_abs_cos": float(cos.abs().sum((1, 2)).mean() / (E * (E - 1))),
            "mean_max_cos": float(cos.max(dim=2).values.mean())}


def weight_orthogonality(gate_up, down, chunk: int = 1 << 18) -> dict:
    """Cosine between the flattened weights of different experts (column chunks: no extra copy of them)."""
    g = torch.zeros(E, E, dtype=torch.float64)
    dim = 0
    for w in (gate_up.reshape(E, -1), down.reshape(E, -1)):
        dim += w.shape[1]
        for c0 in range(0, w.shape[1], chunk):
            part = w[:, c0:c0 + chunk].float()
            g += (part @ part.T).double()
    n = g.diagonal().sqrt()
    cos = g / (n[:, None] * n[None, :])
    cos.fill_diagonal_(0)
    return {"mean_cos": float(cos.sum() / (E * (E - 1))), "mean_max_cos": float(cos.max(1).values.mean()),
            "max_cos": float(cos.max()), "random_scale": float(1 / dim ** 0.5)}
