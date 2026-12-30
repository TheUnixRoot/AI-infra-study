"""B3.11 · E0a: matemáticas de la medición (PyTorch FP32, CPU o CUDA, sin `fla` ni Triton).

- `bf16_rne`: redondeo a BF16 al par más cercano emulado en FP32 con aritmética de bits (vale en Pascal `sm_61`).
- `transition_norm`: norma espectral exacta de A_t = alpha_t * prod_j (I - beta_j k_j k_j^T) con las claves reales.
- `delta_chunk`: recurrencia delta por bloques sobre la secuencia virtual (GDP n_h -> GDN), en FP32 exacto o con los
  puntos de redondeo BF16 del kernel `fla-core 0.6.1` (ver PREREGISTRATION_E0a.md §5).
- `HeadStats`: acumuladores por cabeza (cos(k1,k2), alpha, ||v||, beta > 1.9, max ||A_t||_2) con instantáneas por longitud.
"""
from __future__ import annotations

import torch

BF16_MASK = -65536  # 0xFFFF0000 como int32


def bf16_rne(x: torch.Tensor) -> torch.Tensor:
    """Redondeo FP32 -> BF16 al par más cercano, devuelto en FP32. NaN se conserva; desbordes van a inf."""
    xf = x.float().contiguous()
    xi = xf.view(torch.int32)
    lsb = (xi >> 16) & 1
    r = ((xi + 0x7FFF + lsb) & BF16_MASK).view(torch.float32)
    return torch.where(torch.isnan(xf), xf, r)


def transition_norm(k: torch.Tensor, beta: torch.Tensor, log_alpha: torch.Tensor) -> torch.Tensor:
    """||A_t||_2 exacta.

    k: [..., nh, K] (tal como entra en el núcleo, ya normalizada), beta: [..., nh], log_alpha: [...].
    Orden del producto: el sub-paso j=0 se aplica primero (gdp_recurrent_reference), A = H_{nh-1} ... H_0 * alpha.
    En el complemento de span{k_j} A actúa como alpha * I, así que ||A||_2 = alpha * max(1, sigma_max(M)) con M la
    restricción 2x2 (o 1x1) al span, obtenida por QR (vale también si k_1 y k_2 son colineales).
    """
    alpha = torch.exp(log_alpha.float())
    k = k.float()
    beta = beta.float()
    nh = k.shape[-2]
    if nh == 1:
        kk = (k[..., 0, :] ** 2).sum(-1)
        m = (1.0 - beta[..., 0] * kk).abs()
        return alpha * torch.clamp(m, min=1.0)
    if nh != 2:
        raise ValueError("solo n_h = 1 o 2")
    lead = k.shape[:-2]
    mat = k.transpose(-1, -2).reshape(-1, k.shape[-1], 2)          # [N, K, 2]
    _, r = torch.linalg.qr(mat)                                      # c_j = R[:, j]
    c0, c1 = r[:, :, 0], r[:, :, 1]                                  # [N, 2]
    b = beta.reshape(-1, 2)
    eye = torch.eye(2, dtype=torch.float32, device=k.device).expand(mat.shape[0], 2, 2)
    h0 = eye - b[:, 0, None, None] * c0[:, :, None] * c0[:, None, :]
    h1 = eye - b[:, 1, None, None] * c1[:, :, None] * c1[:, None, :]
    smax = torch.linalg.matrix_norm(h1 @ h0, ord=2).reshape(lead)
    return alpha * torch.clamp(smax, min=1.0)


def pack_virtual(k, v, log_alpha, beta):
    """[B,T,H,nh,*] -> secuencia virtual [B,T*nh,H,*]; el decaimiento va en el sub-paso j=0 (igual que gdp.py)."""
    B, T, H, nh, K = k.shape
    Vd = v.shape[-1]
    kv = k.permute(0, 1, 3, 2, 4).reshape(B, T * nh, H, K)
    vv = v.permute(0, 1, 3, 2, 4).reshape(B, T * nh, H, Vd)
    bv = beta.permute(0, 1, 3, 2).reshape(B, T * nh, H)
    zeros = torch.zeros(B, T, nh - 1, H, dtype=log_alpha.dtype, device=log_alpha.device)
    gv = torch.cat([log_alpha.unsqueeze(2), zeros], dim=2).reshape(B, T * nh, H)
    return kv, vv, gv, bv


def delta_chunk(k, v, log_alpha, beta, S0=None, q=None, chunk=64, bf16=False):
    """Regla delta con compuertas por bloques (forma WY, la de `fla`) sobre k [B,T,H,nh,K], v [B,T,H,nh,V].

    bf16=False: FP32 exacto (igual a la recurrencia token a token salvo redondeo FP32).
    bf16=True : puntos de redondeo de `fla-core 0.6.1` (chunk_fwd_h.py del GDP):
       entradas k, v, beta (y q) en BF16;  w, u (WY) guardados en BF16;
       v_new = u - w @ bf16(S)  (L150: el estado se lee en BF16) y se guarda en BF16 (L184);
       el estado se acumula en FP32 entre bloques (L77/L187); la salida lee bf16(S) (h por bloque en k.dtype, L241).
    q (opcional): [B,T,Hq,K] para devolver también o [B,T,Hq,V] (solo del último sub-paso de cada token).
    Devuelve (S [B,H,K,V], o o None).
    """
    rnd = bf16_rne if bf16 else (lambda t: t)
    B, T, H, nh, K = k.shape
    Vd = v.shape[-1]
    kv, vv, gv, bv = pack_virtual(k.float(), v.float(), log_alpha.float(), beta.float())
    kv, vv, bv = rnd(kv), rnd(vv), rnd(bv)
    Tv = T * nh
    S = torch.zeros(B, H, K, Vd, dtype=torch.float32, device=k.device) if S0 is None else S0.float().clone()
    if q is not None:
        Hq = q.shape[2]
        R = Hq // H
        qv = torch.zeros(B, T, nh, Hq, K, dtype=torch.float32, device=k.device)
        qv[:, :, nh - 1] = rnd(q.float())
        qv = qv.reshape(B, Tv, H, R, K)
        outs = []
    for c0 in range(0, Tv, chunk):
        sl = slice(c0, min(Tv, c0 + chunk))
        C = sl.stop - sl.start
        kc = kv[:, sl].transpose(1, 2)                       # [B,H,C,K]
        vc = vv[:, sl].transpose(1, 2)                       # [B,H,C,V]
        bc = bv[:, sl].transpose(1, 2)                       # [B,H,C]
        G = gv[:, sl].transpose(1, 2).cumsum(-1)             # [B,H,C]
        gam = torch.exp(G)
        causal = torch.ones(C, C, dtype=torch.bool, device=k.device).tril()
        Dm = torch.exp((G[..., :, None] - G[..., None, :]).masked_fill(~causal, float("-inf")))
        A = (bc[..., :, None] * Dm * (kc @ kc.transpose(-1, -2))).tril(-1)
        eye = torch.eye(C, device=k.device, dtype=torch.float32)
        Tinv_rhs = torch.linalg.solve_triangular(
            eye + A, torch.cat([bc[..., None] * vc, bc[..., None] * gam[..., None] * kc], dim=-1),
            upper=False, unitriangular=True)
        u, w = rnd(Tinv_rhs[..., :Vd]), rnd(Tinv_rhs[..., Vd:])  # [B,H,C,V], [B,H,C,K]
        S_read = rnd(S)
        v_new = rnd(u - w @ S_read)                            # = U de gdn_chunk_torch en FP32
        if q is not None:
            qc = qv[:, sl].permute(0, 2, 3, 1, 4)              # [B,H,R,C,K]
            qk = qc @ kc.unsqueeze(2).transpose(-1, -2)
            o = gam[:, :, None, :, None] * (qc @ S_read.unsqueeze(2)) + (qk * Dm.unsqueeze(2)) @ v_new.unsqueeze(2)
            outs.append(o)
        wdec = torch.exp(G[..., -1:] - G)
        S = gam[..., -1, None, None] * S + (kc * wdec[..., None]).transpose(-1, -2) @ v_new
    if q is None:
        return S, None
    o = torch.cat(outs, dim=3)                                 # [B,H,R,Tv,V]
    o = o.permute(0, 3, 1, 2, 4).reshape(B, Tv, H * o.shape[2], Vd)
    return S, o[:, nh - 1:: nh]


def reference_recurrence(k, v, log_alpha, beta, S0=None, dtype=torch.float64):
    """Oráculo token a token (igual que gdp_recurrent_reference de los checkpoints)."""
    B, T, H, nh, K = k.shape
    kf, vf, la, bt = (x.to(dtype) for x in (k, v, log_alpha, beta))
    S = torch.zeros(B, H, K, v.shape[-1], dtype=dtype, device=k.device) if S0 is None else S0.to(dtype).clone()
    for t in range(T):
        S = torch.exp(la[:, t])[..., None, None] * S
        for j in range(nh):
            kt, vt = kf[:, t, :, j], vf[:, t, :, j]
            Sk = torch.einsum("bhkv,bhk->bhv", S, kt)
            S = S + kt[..., :, None] * (bt[:, t, :, j][..., None] * (vt - Sk))[..., None, :]
    return S


class HeadStats:
    """Acumula por capa y cabeza las magnitudes de la §5; `snapshot(L)` congela los valores a la longitud L."""

    def __init__(self):
        self.cos = {}       # layer -> list of [T, H] tensors (|cos(k1,k2)|)
        self.alpha = {}     # layer -> list of [T, H]
        self.vnorm = {}     # layer -> list of [T, H]
        self.b19 = {}       # layer -> list of [T, H] (bool como float)
        self.a2max = {}     # layer -> [H] running max
        self.snaps = {}     # L -> {layer: dict}

    def update(self, layer, k, v, beta, log_alpha):
        """k [B,T,H,nh,K], v [B,T,H,nh,V], beta [B,T,H,nh], log_alpha [B,T,H] (B = 1)."""
        k0 = k[0].float()
        nh = k0.shape[-2]
        if nh >= 2:
            c = (k0[..., 0, :] * k0[..., 1, :]).sum(-1) / (k0[..., 0, :].norm(dim=-1) * k0[..., 1, :].norm(dim=-1) + 1e-12)
            self.cos.setdefault(layer, []).append(c.abs().cpu())
        self.alpha.setdefault(layer, []).append(torch.exp(log_alpha[0].float()).cpu())
        self.vnorm.setdefault(layer, []).append(v[0].float().norm(dim=-1).mean(-1).cpu())
        self.b19.setdefault(layer, []).append((beta[0].float() > 1.9).any(-1).float().cpu())
        a2 = transition_norm(k0, beta[0], log_alpha[0]).amax(0).cpu()   # [H]
        self.a2max[layer] = a2 if layer not in self.a2max else torch.maximum(self.a2max[layer], a2)

    def snapshot(self, L):
        snap = {}
        for layer in self.alpha:
            cat = lambda d: torch.cat(d[layer], 0)  # noqa: E731
            snap[layer] = {
                "cos12_median": cat(self.cos).median(0).values.tolist() if layer in self.cos else None,
                "alpha_mean": cat(self.alpha).mean(0).tolist(),
                "v_norm_mean": cat(self.vnorm).mean(0).tolist(),
                "frac_beta_gt_1_9": cat(self.b19).mean(0).tolist(),
                "max_A2": self.a2max[layer].tolist(),
            }
        self.snaps[L] = snap
