"""Closed-form repair of a pruned MoE layer: ridge regression on the kept experts' down projections.

The pruned routed mixture is  sum_k w_k D_{e_k} h_k  (h = the expert's 512-d hidden activation), which is
linear in the 48 down matrices once routing and h are fixed. The correction dD that best closes the gap to
the teacher's routed mixture solves  (Phi' Phi + lambda I) dD' = Phi' R,  a 24576 x 24576 system per layer.
No gradient descent, no labels, CPU only.
"""
from __future__ import annotations

import torch

import scoring as S

M_ = 512  # expert hidden size


def routed(x, gate, gate_up, act, keep: torch.Tensor, chunk: int = 8192):
    """Top-8 routing among `keep`: slots [N, 8] (index into keep), weights [N, 8], hidden [N, 8, M]."""
    n = x.shape[0]
    g_keep = gate[keep]
    slots = torch.empty(n, S.K, dtype=torch.long)
    w = torch.empty(n, S.K)
    h = torch.empty(n, S.K, M_)
    for c0 in range(0, n, chunk):
        xc = x[c0:c0 + chunk].float()
        val, idx = torch.softmax(xc @ g_keep.T, -1).topk(S.K, -1)
        slots[c0:c0 + chunk] = idx
        w[c0:c0 + chunk] = val / val.sum(-1, keepdim=True)
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        start = 0
        out = torch.empty(flat.numel(), M_)
        for j, c in enumerate(torch.bincount(flat, minlength=keep.numel()).tolist()):
            if not c:
                continue
            pos = order[start:start + c]
            start += c
            a, u = (xc[pos // S.K] @ gate_up[keep[j]].T).chunk(2, -1)
            out[pos] = act(a) * u
        h[c0:c0 + chunk] = out.view(-1, S.K, M_)
    return slots, w, h


def mixture(slots, w, h, down: torch.Tensor, chunk: int = 8192):
    """sum_k w_k D_{slot_k} h_k with down = [n_keep, H, M]."""
    n = slots.shape[0]
    out = torch.zeros(n, down.shape[1])
    for c0 in range(0, n, chunk):
        sl, wc = slots[c0:c0 + chunk].reshape(-1), (w[c0:c0 + chunk, :, None] * h[c0:c0 + chunk]).reshape(-1, M_)
        part = torch.zeros(sl.numel(), down.shape[1])
        order = torch.argsort(sl, stable=True)
        start = 0
        for j, c in enumerate(torch.bincount(sl, minlength=down.shape[0]).tolist()):
            if not c:
                continue
            pos = order[start:start + c]
            start += c
            part[pos] = wc[pos] @ down[j].T
        out[c0:c0 + chunk] = part.view(-1, S.K, down.shape[1]).sum(1)
    return out


def normal_equations(slots, w, h, resid, n_keep: int):
    """G = Phi' Phi [n_keep*M]^2 and B = Phi' R, accumulated block by block (only co-routed expert pairs)."""
    n = slots.shape[0]
    dim = n_keep * M_
    G = torch.zeros(dim, dim)
    B = torch.zeros(dim, resid.shape[1])
    where = torch.full((n, n_keep), -1, dtype=torch.int8)
    where.scatter_(1, slots, torch.arange(S.K, dtype=torch.int8).expand(n, -1))
    for i in range(n_keep):
        ti = torch.where(where[:, i] >= 0)[0]
        if not ti.numel():
            continue
        si = where[ti, i].long()
        Hi = h[ti, si] * w[ti, si, None]
        B[i * M_:(i + 1) * M_] = Hi.T @ resid[ti]
        for j in range(i, n_keep):
            sel = where[ti, j] >= 0
            if not sel.any():
                continue
            tj = ti[sel]
            sj = where[tj, j].long()
            block = Hi[sel].T @ (h[tj, sj] * w[tj, sj, None])
            G[i * M_:(i + 1) * M_, j * M_:(j + 1) * M_] = block
            if j != i:
                G[j * M_:(j + 1) * M_, i * M_:(i + 1) * M_] = block.T
    return G, B


def solve(G, B, lam_rel: float):
    """dD [n_keep, H, M] with lambda = lam_rel * mean diagonal of G. G is modified and restored."""
    diag = G.diagonal()
    base = diag.clone()
    lam = float(lam_rel * base.mean())
    jitter = lam
    while True:
        diag.copy_(base + jitter)
        L, info = torch.linalg.cholesky_ex(G)
        if int(info) == 0:
            break
        jitter *= 10
    diag.copy_(base)
    X = torch.cholesky_solve(B, L)
    del L
    return X.view(B.shape[0] // M_, M_, B.shape[1]).transpose(1, 2).contiguous()


def rel_err(pred, target):
    return float(((pred - target).square().sum(-1) / target.square().sum(-1).clamp_min(1e-12)).mean())
