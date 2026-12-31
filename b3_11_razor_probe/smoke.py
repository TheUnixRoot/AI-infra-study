#!/usr/bin/env python
"""Offline check (no download, < 30 s) of the sparse scoring code against a dense reference.

Tiny random MoE: the statistics of scoring.score_block (9 experts per token) must equal the ones obtained
by evaluating all experts and applying the definitions directly. It tests code, it measures nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refit as R  # noqa: E402
import scoring as S  # noqa: E402


def check_refit():
    """refit.py on a tiny case: routed mixture, normal equations and solution against brute force."""
    R.M_ = 6
    n, h_dim, keep = 300, 10, torch.arange(12) * 3
    gate, x = torch.randn(64, h_dim), torch.randn(n, h_dim)
    gate_up, down = torch.randn(64, 2 * R.M_, h_dim), torch.randn(64, h_dim, R.M_)
    slots, w, h = R.routed(x, gate, gate_up, torch.nn.functional.silu, keep, chunk=64)
    phi = torch.zeros(n, keep.numel() * R.M_)
    for t in range(n):
        for k in range(S.K):
            j = int(slots[t, k])
            a, u = (x[t] @ gate_up[keep[j]].T).chunk(2)
            assert torch.allclose(torch.nn.functional.silu(a) * u, h[t, k], atol=1e-5), "hidden"
            phi[t, j * R.M_:(j + 1) * R.M_] = w[t, k] * h[t, k]
    kept = down[keep]
    assert torch.allclose(R.mixture(slots, w, h, kept, chunk=64),
                          phi @ kept.transpose(1, 2).reshape(-1, h_dim), atol=1e-4), "mixture"
    resid = torch.randn(n, h_dim)
    G, B = R.normal_equations(slots, w, h, resid, keep.numel())
    assert torch.allclose(G, phi.T @ phi, atol=1e-3) and torch.allclose(B, phi.T @ resid, atol=1e-3), "normal equations"
    delta = R.solve(G, B, 1e-3)
    lam = 1e-3 * (phi.T @ phi).diagonal().mean()
    want = torch.linalg.solve(phi.T @ phi + lam * torch.eye(phi.shape[1]), phi.T @ resid)
    assert torch.allclose(R.mixture(slots, w, h, delta), phi @ want, atol=1e-3), "solution"


def main():
    torch.manual_seed(0)
    h, m, n = 32, 16, 200
    gate = torch.randn(S.E, h)
    gate_up, down = torch.randn(S.E, 2 * m, h) * 0.1, torch.randn(S.E, h, m) * 0.1
    act = torch.nn.functional.silu
    x = torch.randn(n, h)

    stats = S.new_stats()
    mine = S.score_block(x, gate, gate_up, down, act, stats, 0)

    f = torch.stack([S.expert_out(x, gate_up[e], down[e], act) for e in range(S.E)], 1)      # [n, E, h]
    p = torch.softmax(x @ gate.T, -1)
    val, idx = p.topk(S.K + 1, -1)
    w, wr = val[:, :S.K] / val[:, :S.K].sum(-1, keepdim=True), val[:, S.K] / val[:, :S.K].sum(-1)
    fk = f.gather(1, idx.unsqueeze(-1).expand(-1, -1, h))
    c = (w.unsqueeze(-1) * fk[:, :S.K]).sum(1)
    assert torch.allclose(mine, c, atol=1e-5), "routed mixture"

    r = fk - c.unsqueeze(1)
    ref = torch.zeros(S.E)
    cnt = torch.zeros(S.E)
    for t in range(n):
        for k in range(S.K):
            e = int(idx[t, k])
            shift = w[t, k] * r[t, k] - wr[t] * r[t, S.K]
            ref[e] += (shift.norm() / (1 - w[t, k] + wr[t])) ** 2
            cnt[e] += 1
    rms = (ref / cnt.clamp_min(1)).sqrt()
    assert torch.allclose(S.criteria(stats)["razor"].float(), rms, rtol=1e-4, atol=1e-6), "RAZOR score"

    # one expert dominating the gate: the float64 path against a float64 brute force of the definition
    peaked = gate.clone()
    peaked[5] = 40.0 * x[0] / x[0].square().sum()          # logit of expert 5 on token 0 is 40
    x1 = x[:1]
    st = S.new_stats()
    S.score_block(x1, peaked, gate_up, down, act, st, 0)
    assert st["dominated"].sum() == 1, "dominated token not detected"
    lg = (x1 @ peaked.T).double()[0]
    top9 = lg.topk(S.K + 1).indices
    ff = torch.stack([S.expert_out(x1, gate_up[e], down[e], act)[0] for e in top9]).double()
    before = lg[top9[:S.K]].softmax(0) @ ff[:S.K]
    for i in range(S.K):
        cut = lg[top9].clone()
        cut[i] = float("-inf")
        want = (before - cut.softmax(0) @ ff).norm()
        got = st["razor"][0, top9[i]]
        assert abs(got - want) <= 1e-3 * want + 1e-12, ("dominated RAZOR", i, float(got), float(want))

    G, pp = S.all_expert_gram(x[:16], gate, gate_up, down, act)
    _, hh, cc = S.teacher_target(G, pp)
    assert abs(S.local_error(G, pp, hh, cc, torch.ones(S.E, dtype=torch.bool))) < 1e-4, "local error"
    assert S.greedy(G, pp, hh, cc, 8).numel() == 8
    check_refit()
    print("smoke OK: sparse scoring == dense reference; closed-form refit == brute force")


if __name__ == "__main__":
    main()
