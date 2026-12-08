#!/usr/bin/env python3
"""Forward de referencia del bloque feed-forward de Gemma 4 con MoE (Fase D, §5.2 de DESIGN.md). Funciones puras de torch, sin dependencia de `transformers`.

Transcribe lo leido en `transformers 5.26.0` (`modeling_gemma4.py`: `Gemma4TextRouter`, `Gemma4TextExperts`, `Gemma4TextDecoderLayer`) y se prueba contra esos
mismos modulos con pesos aleatorios minusculos (tests/test_moe_ref.py). NO se ha ejecutado sobre ningun peso del 26B-A4B; la atencion no esta aqui (es la de
`Gemma4Ref`, ya validada en el E2B).

    residual ──► pre_feedforward_layernorm ──► MLP denso ───────────► post_feedforward_layernorm_1 ─┐
        │                                                                                              ├─ suma ─► post_feedforward_layernorm ─► + residual
        ├─► router(residual) ──► (top-k pesos, indices)                                                │
        └─► pre_feedforward_layernorm_2 ──► expertos(indices, pesos) ─► post_feedforward_layernorm_2 ─┘
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def rms(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """RMSNorm de Gemma 4: en fp32, `x * (mean(x^2) + eps)^-0.5` y, si hay escala, `* weight` (NO `1 + weight`); vuelve al dtype de entrada."""
    y = x.float()
    y = y * torch.pow(y.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def router(x: torch.Tensor, proj: torch.Tensor, scale: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int, eps: float):
    """x [N, H] = el residual ANTES de la norma del bloque. proj [E, H], scale [H], per_expert_scale [E].
    Devuelve (probabilidades [N, E], pesos [N, K], indices [N, K]).

    softmax sobre TODOS los expertos (fp32) -> top-k -> renormaliza SOLO entre los k elegidos -> multiplica por per_expert_scale[indices].
    Como la renormalizacion cancela el denominador del softmax, el peso de un experto elegido depende solo de la razon entre los logits de los elegidos:
    borrar expertos no obliga a reescalar nada (el efecto es cual experto ocupa el hueco del ausente)."""
    h = rms(x, None, eps) * scale * (x.shape[-1] ** -0.5)
    probs = F.softmax(F.linear(h, proj), dim=-1, dtype=torch.float32)
    w, idx = torch.topk(probs, k=top_k, dim=-1)
    w = w / w.sum(dim=-1, keepdim=True)
    return probs, w * per_expert_scale[idx], idx


def experts(x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor, act=None) -> torch.Tensor:
    """x [N, H] (ya normalizado con pre_feedforward_layernorm_2); idx/w [N, K]; gate_up [E, 2I, H]; down [E, H, I].
    gate = primera mitad de la salida de gate_up, up = la segunda (`chunk(2, -1)`); sale `act(gate) * up -> down`, ponderado por w y acumulado por token.
    Un indice >= E (el hueco que `transformers` reserva con `num_experts + 1` clases) se salta."""
    act = act or (lambda t: F.gelu(t, approximate="tanh"))
    n_exp = gate_up.shape[0]
    out = torch.zeros_like(x)
    for e in torch.unique(idx).tolist():
        if e >= n_exp:
            continue
        tok, k = torch.where(idx == e)
        g, u = F.linear(x[tok], gate_up[e]).chunk(2, dim=-1)
        y = F.linear(act(g) * u, down[e]) * w[tok, k, None]
        out.index_add_(0, tok, y.to(out.dtype))
    return out


def moe_ffn_block(residual: torch.Tensor, p: dict, top_k: int, eps: float) -> torch.Tensor:
    """residual [B, T, H] (salida de la atencion + su residual) -> estado tras el bloque feed-forward (incluye el `+ residual` final).
    `p`: pre_ff_norm, pre_ff_norm_2, post_ff_norm, post_ff_norm_1, post_ff_norm_2 (pesos [H]); mlp_gate, mlp_up [I_d, H], mlp_down [H, I_d];
    router_proj [E, H], router_scale [H], per_expert_scale [E]; gate_up [E, 2I, H], down [E, H, I]."""
    shape = residual.shape
    flat = residual.reshape(-1, shape[-1])
    h = rms(residual, p["pre_ff_norm"], eps)
    dense = F.linear(F.gelu(F.linear(h, p["mlp_gate"]), approximate="tanh") * F.linear(h, p["mlp_up"]), p["mlp_down"])
    h1 = rms(dense, p["post_ff_norm_1"], eps)
    _, w, idx = router(flat, p["router_proj"], p["router_scale"], p["per_expert_scale"], top_k, eps)
    h2 = experts(rms(flat, p["pre_ff_norm_2"], eps), idx, w, p["gate_up"], p["down"]).reshape(shape)
    h2 = rms(h2, p["post_ff_norm_2"], eps)
    return residual + rms(h1 + h2, p["post_ff_norm"], eps)


def prune_layer(p: dict, keep: torch.Tensor) -> dict:
    """Poda de UNA capa: conserva los expertos `keep` (indices en orden). Recorta la dimension 0 de los 4 tensores con un valor por experto y no toca nada mas
    (`router_scale [H]` es por canal, no por experto)."""
    keep = keep.to(torch.long)
    q = dict(p)
    for k in ("router_proj", "per_expert_scale", "gate_up", "down"):
        q[k] = p[k][keep].contiguous()
    return q
