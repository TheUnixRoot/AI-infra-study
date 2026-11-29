#!/usr/bin/env python3
"""Pure PyTorch reference forward for Gemma 4 (E2B/E4B/31B), mirroring prism-src `src/models/gemma4.cpp`.

Everything model-specific is read from GGUF metadata, nothing is assumed:
  - `has_ple`            : gemma4.embedding_length_per_layer_input > 0 (per-layer embeddings, E2B/E4B).
  - `n_kv_shared`        : gemma4.attention.shared_kv_layers (layers >= n_layer - n_kv_shared reuse the KV of the
                           last KV-owning layer of the same type: SWA -> n_kv_from_start-2, global -> n_kv_from_start-1).
  - `k_eq_v`             : a KV-owning layer without attn_v.weight uses the raw K projection as V (before K-norm/RoPE).
  - per-layer head dim / rope base / sliding window / FFN width come from the metadata arrays.
Weights are memory-mapped and converted to float32 per use, so the 9 GiB F16 file never has to fit in RAM.
`override` lets GPTQ swap in already-quantized weights; `hook` receives the input of every linear layer.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from gguf_io import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    kv_as_dict,
    read_gguf_header,
)


def _arr(v, n: int, dtype=np.int64) -> np.ndarray:
    """Decode a GGUF KV that may be a scalar or an (elem_type, raw bytes) array into a length-n vector."""
    if isinstance(v, tuple):
        et, raw = v
        np_dt = {5: np.int32, 4: np.uint32, 7: np.uint8, 6: np.float32, 0: np.uint8, 1: np.int8}[et]
        a = np.frombuffer(raw, dtype=np_dt)
        assert a.size == n, f"array length {a.size} != n_layer {n}"
        return a.astype(dtype)
    return np.full(n, v, dtype=dtype)


class Gemma4Ref:
    def __init__(self, path: Path, device: str = "cpu"):
        self.path = Path(path)
        self.device = torch.device(device)
        hdr = read_gguf_header(self.path)
        kv = kv_as_dict(hdr)
        assert kv["general.architecture"] == "gemma4", kv["general.architecture"]
        self.kv = kv
        self.tinfo = {t["name"]: t for t in hdr["tensors"]}
        self.data_start = hdr["data_start"]
        self.mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        self.override: dict[str, torch.Tensor] = {}

        L = int(kv["gemma4.block_count"])
        self.n_layer = L
        self.n_embd = int(kv["gemma4.embedding_length"])
        self.n_head = _arr(kv["gemma4.attention.head_count"], L)
        self.n_head_kv = _arr(kv["gemma4.attention.head_count_kv"], L)
        self.n_ff = _arr(kv["gemma4.feed_forward_length"], L)
        self.is_swa = _arr(kv["gemma4.attention.sliding_window_pattern"], L).astype(bool)
        self.eps = float(kv["gemma4.attention.layer_norm_rms_epsilon"])
        self.n_swa = int(kv["gemma4.attention.sliding_window"])
        self.softcap = float(kv.get("gemma4.final_logit_softcapping", 0.0))
        self.hd_full = int(kv["gemma4.attention.key_length"])
        self.hd_swa = int(kv["gemma4.attention.key_length_swa"])
        self.rot_full = int(kv.get("gemma4.rope.dimension_count", self.hd_full))
        self.rot_swa = int(kv.get("gemma4.rope.dimension_count_swa", self.hd_swa))
        self.base_full = float(kv["gemma4.rope.freq_base"])
        self.base_swa = float(kv.get("gemma4.rope.freq_base_swa", self.base_full))

        # Interruptor 1: PLE
        self.n_ple = int(kv.get("gemma4.embedding_length_per_layer_input", 0))
        self.has_ple = self.n_ple > 0
        # Interruptor 2: KV sharing
        self.n_kv_shared = int(kv.get("gemma4.attention.shared_kv_layers", 0))
        self.n_kv_from_start = L - self.n_kv_shared
        # Interruptor 3: k_eq_v (only meaningful for KV-owning layers)
        self.k_eq_v = [self.has_kv(i) and f"blk.{i}.attn_v.weight" not in self.tinfo for i in range(L)]
        self.tied_output = "output.weight" not in self.tinfo
        self.rope_freqs = self.w("rope_freqs.weight") if "rope_freqs.weight" in self.tinfo else None

    # ---- layer topology --------------------------------------------------------------------------
    def has_kv(self, il: int) -> bool:
        return il < self.n_kv_from_start

    def kv_source(self, il: int) -> int:
        if self.has_kv(il):
            return il
        return self.n_kv_from_start - (2 if self.is_swa[il] else 1)

    def head_dim(self, il: int) -> int:
        return self.hd_swa if self.is_swa[il] else self.hd_full

    # ---- weights ---------------------------------------------------------------------------------
    def w(self, name: str, rows: torch.Tensor | None = None) -> torch.Tensor:
        """float32 tensor in row-major [out, in] (reversed GGUF dims). `rows` gathers dim-0 rows only."""
        if name in self.override:
            t = self.override[name]
            return t if rows is None else t[rows]
        t = self.tinfo[name]
        dims = t["dims"]
        shape = tuple(reversed(dims))
        ty = int(t["type"])
        itemsize = {GGML_TYPE_F32: 4, GGML_TYPE_F16: 2, GGML_TYPE_BF16: 2}[ty]
        n = int(math.prod(dims))
        off = self.data_start + int(t["offset"])
        raw = self.mm[off : off + n * itemsize]
        if ty == GGML_TYPE_F32:
            a = np.frombuffer(raw, dtype="<f4").reshape(shape)
        elif ty == GGML_TYPE_F16:
            a = np.frombuffer(raw, dtype="<f2").reshape(shape)
        else:
            a = np.frombuffer(raw, dtype="<u2").reshape(shape)
        if rows is not None:
            a = a[rows.cpu().numpy()]
        if ty == GGML_TYPE_BF16:
            a = (a.astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(np.ascontiguousarray(a)).to(self.device, torch.float32)

    # ---- primitives ------------------------------------------------------------------------------
    def rms(self, x: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return y if weight is None else y * weight

    def rope(self, x: torch.Tensor, pos: torch.Tensor, il: int) -> torch.Tensor:
        """NEOX RoPE on [T, heads, hd]; global layers use rope_freqs.weight as per-pair divisors (proportional RoPE)."""
        swa = bool(self.is_swa[il])
        n_rot = self.rot_swa if swa else self.rot_full
        base = self.base_swa if swa else self.base_full
        half = n_rot // 2
        inv = base ** (-2.0 * torch.arange(half, dtype=torch.float32, device=x.device) / n_rot)
        if not swa and self.rope_freqs is not None:
            inv = inv / self.rope_freqs[:half]
        ang = pos.to(torch.float32)[:, None] * inv[None, :]
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
        x1, x2 = x[..., :half], x[..., half:n_rot]
        out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., n_rot:]], dim=-1)
        return out

    def linear(self, name: str, x: torch.Tensor, hook: Callable | None) -> torch.Tensor:
        if hook is not None:
            hook(name, x)
        return x @ self.w(name).T

    # ---- model -----------------------------------------------------------------------------------
    def preload_globals(self) -> None:
        """Keep the small global tensors resident on the device (not the 768 MiB / 4.4 GiB embeddings)."""
        for n in ("output_norm.weight", "per_layer_model_proj.weight", "per_layer_proj_norm.weight"):
            if n in self.tinfo:
                self.override[n] = self.w(n)

    def preload_layer(self, il: int) -> dict[str, torch.Tensor]:
        """Load every tensor of block `il` as float32 onto the device (stored in `override`)."""
        loaded = {}
        for n in self.tinfo:
            if n.startswith(f"blk.{il}."):
                loaded[n] = self.w(n)
        self.override.update(loaded)
        return loaded

    def drop_layer(self, il: int) -> None:
        for n in [k for k in self.override if k.startswith(f"blk.{il}.")]:
            del self.override[n]

    def embed(self, tokens: torch.Tensor):
        """tokens [..., T] -> (scaled token embeddings [..., T, n_embd], PLE inputs [..., T, n_layer, n_ple] or None)."""
        x = self.w("token_embd.weight", rows=tokens) * math.sqrt(self.n_embd)
        if not self.has_ple:
            return x, None
        lead = x.shape[:-1]
        ple_tok = self.w("per_layer_token_embd.weight", rows=tokens) * math.sqrt(self.n_ple)
        proj = (x @ self.w("per_layer_model_proj.weight").T) * (1.0 / math.sqrt(self.n_embd))
        proj = self.rms(proj.reshape(*lead, self.n_layer, self.n_ple), self.w("per_layer_proj_norm.weight"))
        ple = (proj + ple_tok.reshape(*lead, self.n_layer, self.n_ple)) * (1.0 / math.sqrt(2.0))
        return x, ple

    def layer(
        self,
        il: int,
        x: torch.Tensor,
        ple_il: torch.Tensor | None,
        pos: torch.Tensor,
        kv_store: dict[int, tuple[torch.Tensor, torch.Tensor]],
        hook: Callable | None = None,
    ) -> torch.Tensor:
        """x [B, T, n_embd]; pos [T]; ple_il [B, T, n_ple] or None; kv_store entries are [B, T, nkv, hd]."""
        B, T = x.shape[0], x.shape[1]
        hd = self.head_dim(il)
        nh, nkv = int(self.n_head[il]), int(self.n_head_kv[il])
        p = f"blk.{il}."

        h = self.rms(x, self.w(p + "attn_norm.weight"))
        q = self.linear(p + "attn_q.weight", h, hook).reshape(B, T, nh, hd)
        q = self.rope(self.rms(q, self.w(p + "attn_q_norm.weight")), pos, il)

        if self.has_kv(il):
            k_raw = self.linear(p + "attn_k.weight", h, hook)
            if self.k_eq_v[il]:
                v_raw = k_raw  # no attn_v.weight: V is the raw K projection (pre K-norm, pre RoPE)
            else:
                v_raw = self.linear(p + "attn_v.weight", h, hook)
            k = self.rope(self.rms(k_raw.reshape(B, T, nkv, hd), self.w(p + "attn_k_norm.weight")), pos, il)
            v = self.rms(v_raw.reshape(B, T, nkv, hd), None)  # weightless RMS norm, no RoPE
            kv_store[il] = (k, v)
        else:
            k, v = kv_store[self.kv_source(il)]

        rep = nh // nkv
        kk, vv = k.repeat_interleave(rep, dim=2), v.repeat_interleave(rep, dim=2)  # [B, T, nh, hd]
        scores = torch.einsum("bqhd,bkhd->bhqk", q, kk)  # attention scale is 1.0
        i = torch.arange(T, device=x.device)
        d = i[:, None] - i[None, :]
        allowed = d >= 0
        if self.is_swa[il]:
            allowed &= d < self.n_swa
        scores = scores.masked_fill(~allowed[None, None], float("-inf"))
        ctx = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), vv).reshape(B, T, nh * hd)
        a = self.linear(p + "attn_output.weight", ctx, hook)
        a = self.rms(a, self.w(p + "post_attention_norm.weight"))
        attn_out = x + a

        h = self.rms(attn_out, self.w(p + "ffn_norm.weight"))
        if hook is not None:
            hook(p + "ffn_gate.weight", h)
            hook(p + "ffn_up.weight", h)
        g = F.gelu(h @ self.w(p + "ffn_gate.weight").T, approximate="tanh")
        u = h @ self.w(p + "ffn_up.weight").T
        f = self.linear(p + "ffn_down.weight", g * u, hook)
        cur = self.rms(f, self.w(p + "post_ffw_norm.weight")) + attn_out

        if self.has_ple:
            gate = F.gelu(cur @ self.w(p + "inp_gate.weight").T, approximate="tanh") * ple_il
            pe = self.rms(gate @ self.w(p + "proj.weight").T, self.w(p + "post_norm.weight"))
            cur = cur + pe
        if p + "layer_output_scale.weight" in self.tinfo:
            cur = cur * self.w(p + "layer_output_scale.weight")
        return cur

    def head(self, x: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
        h = self.rms(x, self.w("output_norm.weight"))
        name = "token_embd.weight" if self.tied_output else "output.weight"
        t = self.tinfo[name]
        V = int(t["dims"][1])
        out = []
        for s in range(0, V, chunk):
            rows = torch.arange(s, min(V, s + chunk))
            out.append(h @ self.w(name, rows=rows).T)
        lg = torch.cat(out, dim=-1)
        if self.softcap:
            lg = torch.tanh(lg / self.softcap) * self.softcap
        return lg

    @torch.no_grad()
    def forward(self, tokens: torch.Tensor, hook: Callable | None = None) -> torch.Tensor:
        """tokens [T] -> logits [T, V]; tokens [B, T] -> logits [B, T, V]."""
        squeeze = tokens.dim() == 1
        tokens = tokens.to(self.device)
        if squeeze:
            tokens = tokens[None]
        x, ple = self.embed(tokens)
        pos = torch.arange(tokens.shape[1], device=self.device)
        kv_store: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for il in range(self.n_layer):
            x = self.layer(il, x, None if ple is None else ple[:, :, il], pos, kv_store, hook)
        out = self.head(x)
        return out[0] if squeeze else out
