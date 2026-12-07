#!/usr/bin/env python3
"""KL-QAT core for N3A-1 (Qwen3.5-2B / 4B): model, bit-exact ternary STE, losses.

Design (see AUDIT_HANDOFF.md):
  * The student lives in the ROTATED basis of the shipped GGUF (prism.hadamard v2, block 512, explicit signs).
    Every foldable projection W_rot is [out, in] with the fold acting on the input axis. Activations are folded
    once per width (x_rot = blockwise((x * s) @ H)), exactly what the runtime does, so the math equals
    `F.linear(x, unfold(W_rot))` without ever unfolding a weight. token_embd is tied: lookup = unfold(row),
    head = F.linear(fold(h), W_rot).
  * Ternary weights are W_eff = q * d_g with q in {-1, 0, +1} (g128 groups on the input axis) and d_g forced on a
    grid that is exactly representable in fp16 (bf16 grid when compute dtype is bf16: bf16 is a subset of fp16 for
    normal numbers, so the bf16 matmul sees EXACTLY the exported weights). `TernarySTE` forward and the exporter
    call the same `ternary_levels`, which makes train == export bit for bit.
  * The student and the BF16 teacher share ONE forward implementation (`HybridLM`), differing only in the linear
    factory. Layout switch for gated-DeltaNet V heads (2B: 16/16 equal heads; 4B: K/V heads 16/32) is the same
    `gptq_ternary.Qwen35Config.v_tiled` flag: tiled -> q/k are `repeat`ed, grouped -> `repeat_interleave`.
  * GDN backends: `fla` (flash-linear-attention, mandatory on GPU) or the exact PyTorch reference
    (`gptq_ternary.delta_net_chunked_torch`, CPU tests and Gate 0 parity only).
"""
from __future__ import annotations

import os

# Lessons of the Qwen4-9B healing run: Hub kernels break model.train() under HF_HUB_OFFLINE=1. Must precede torch/transformers.
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import math  # noqa: E402
import sys  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Iterator  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from klqat_paths import ensure_paths  # noqa: E402

SCRIPT_DIR = ensure_paths()

import n3a1_config  # noqa: E402
from gptq_ternary import (  # noqa: E402
    GGUFTensorStore,
    Qwen35Config,
    apply_partial_neox_rope,
    delta_net_chunked_torch,
    rms_norm,
    rope_cache,
)
from make_bonsai_ablation import sylvester_hadamard  # noqa: E402

GROUP = n3a1_config.GROUP_SIZE          # 128
BLOCK = n3a1_config.HADAMARD_BLOCK      # 512
FP16_MIN_NORMAL = 2.0 ** -14


def assert_no_hub_kernels(cfg_obj: object | None = None) -> None:
    """USE_HUB_KERNELS must be NO and any HF config handed in must have use_kernels False."""
    assert os.environ.get("USE_HUB_KERNELS") == "NO", "USE_HUB_KERNELS must be NO"
    if cfg_obj is not None:
        assert getattr(cfg_obj, "use_kernels", False) is False, "use_kernels must be False"


# ------------------------------------------------------------------------------------------ ternary levels / STE
def grid_scale(d: torch.Tensor, grid: str) -> torch.Tensor:
    """Project an fp32 scale onto the grid (fp16 or bf16 representable, >= fp16 min normal). Returns fp32."""
    if grid not in ("fp16", "bf16"):
        raise ValueError(f"grid must be fp16|bf16, got {grid!r}")
    dt = torch.bfloat16 if grid == "bf16" else torch.float16
    return d.float().clamp_min(FP16_MIN_NORMAL).to(dt).float()


def ternary_levels(w: torch.Tensor, d: torch.Tensor, group: int = GROUP, grid: str = "bf16") -> tuple[torch.Tensor, torch.Tensor]:
    """THE shared definition of the PQ2_0 levels. Returns (q int8 [out,in], dr fp32 [out, in/group]).
    q = clamp(round_half_even(w / dr), -1, 1); effective weight = q * dr."""
    out_f, in_f = w.shape
    if in_f % group:
        raise ValueError(f"in_features {in_f} not a multiple of group {group}")
    dr = grid_scale(d, grid)
    r = w.float().view(out_f, in_f // group, group) / dr[..., None]
    q = torch.round(r).clamp_(-1.0, 1.0)
    return q.to(torch.int8).view(out_f, in_f), dr


class TernarySTE(torch.autograd.Function):
    """Forward: q * d (exact PQ2_0 levels). Backward (straight-through, q treated as constant w.r.t. d):
    dW = g where |w/d| < 1.5 (round+clamp not saturated) else 0;  dd = sum_group g * q.
    NOTE: the LSQ form (q - w/d) would give EXACTLY ZERO scale gradient at the warm start (latent already on the levels);
    gate0/verify_offline assert a non-zero scale gradient."""

    @staticmethod
    def forward(ctx, w, d, group: int, grid: str):
        q8, dr = ternary_levels(w, d, group, grid)
        ctx.save_for_backward(w, d)
        ctx.group, ctx.grid = group, grid
        out_f, in_f = w.shape
        return (q8.float().view(out_f, in_f // group, group) * dr[..., None]).view(out_f, in_f)

    @staticmethod
    def backward(ctx, g):
        w, d = ctx.saved_tensors
        group, grid = ctx.group, ctx.grid
        out_f, in_f = w.shape
        dr = grid_scale(d, grid)
        r = w.float().view(out_f, in_f // group, group) / dr[..., None]
        q = torch.round(r).clamp_(-1.0, 1.0)
        inside = r.abs() < 1.5
        gg = g.float().view(out_f, in_f // group, group)
        gw = (gg * inside).view(out_f, in_f).to(w.dtype)
        gd = (gg * q).sum(-1)
        gd = (gd * (d.float() >= FP16_MIN_NORMAL)).to(d.dtype)
        return gw, gd, None, None


# ------------------------------------------------------------------------------------------ rotation helpers
class FoldSpec:
    """Signs per input width + normalised Sylvester-Walsh-Hadamard block matrix (prism.hadamard v2)."""

    def __init__(self, signs: dict[int, np.ndarray], block: int = BLOCK):
        n3a1_config.assert_hadamard_divisible(signs.keys(), block)
        self.block = block
        self.signs_np = {int(w): np.asarray(s, dtype=np.float32) for w, s in signs.items()}
        for w, s in self.signs_np.items():
            assert s.shape == (w,) and set(np.unique(s).tolist()) <= {-1.0, 1.0}, f"bad signs for width {w}"
        self.H = torch.from_numpy(sylvester_hadamard(block))
        self.signs = {w: torch.from_numpy(s) for w, s in self.signs_np.items()}

    def to(self, device) -> "FoldSpec":
        self.H = self.H.to(device)
        self.signs = {w: s.to(device) for w, s in self.signs.items()}
        return self

    def _follow(self, device) -> None:
        """H and the signs are plain tensors (FoldSpec is not an nn.Module), so `model.to(cuda)` never moved them: the first CUDA Gate 0 on the H100
        failed with 'mat2 is on cpu' (found 2026-12-07, Tanda 0). They now follow the device of the tensor being folded."""
        if self.H.device != torch.device(device):
            self.to(device)

    def fold(self, x: torch.Tensor) -> torch.Tensor:
        """x_rot = blockwise((x * s) @ H) on the last axis, fp32 math, original dtype out."""
        self._follow(x.device)
        w = x.shape[-1]
        xs = x.float() * self.signs[w]
        return (xs.reshape(-1, self.block) @ self.H).reshape(x.shape).to(x.dtype)

    def unfold_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """Inverse for embedding rows [..., width]: (rows_rot @ H) * s (H symmetric orthogonal)."""
        self._follow(rows.device)
        w = rows.shape[-1]
        y = rows.float().reshape(-1, self.block) @ self.H
        return y.reshape(rows.shape) * self.signs[w]


def fold_weight_np(w: np.ndarray, signs: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Reference fold of a weight [out,in] -> W_rot = blockwise((W*s)@H) (same as make_bonsai_ablation.fold_hadamard)."""
    H = sylvester_hadamard(block)
    ws = w.astype(np.float32) * signs[None, :]
    return (ws.reshape(-1, block) @ H).reshape(w.shape)


# ------------------------------------------------------------------------------------------ linear modules
class RotTernaryLinear(nn.Module):
    """Latent fp32 weight in the rotated basis + fp32 group scales; forward uses exact ternary levels."""

    def __init__(self, out_f: int, in_f: int, group: int = GROUP, grid: str = "bf16"):
        super().__init__()
        self.out_f, self.in_f, self.group, self.grid = out_f, in_f, group, grid
        self.weight = nn.Parameter(torch.zeros(out_f, in_f))
        self.d = nn.Parameter(torch.ones(out_f, in_f // group))

    bypass_quant = False   # TEST ONLY: use the latent weight as is (proves the rotated forward == un-rotated teacher)

    def effective(self) -> torch.Tensor:
        if self.bypass_quant:
            return self.weight
        return TernarySTE.apply(self.weight, self.d, self.group, self.grid)

    def levels(self) -> tuple[torch.Tensor, torch.Tensor]:
        return ternary_levels(self.weight.detach(), self.d.detach(), self.group, self.grid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective().to(x.dtype))


class PlainLinear(nn.Module):
    """Frozen teacher linear (un-rotated, bf16/fp32)."""

    def __init__(self, out_f: int, in_f: int, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(out_f, in_f, dtype=dtype), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(x.dtype))


# ------------------------------------------------------------------------------------------ GDN backend
_GDN_BACKEND = {"name": "torch"}


def set_gdn_backend(name: str) -> str:
    """'fla' (required on GPU) | 'torch' (reference) | 'auto' (fla if importable and CUDA available else torch)."""
    if name == "auto":
        try:
            import fla  # noqa: F401
            name = "fla" if torch.cuda.is_available() else "torch"
        except Exception:  # noqa: BLE001
            name = "torch"
    if name == "fla":
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401  (hard requirement, raises if missing)
    elif name not in ("torch", "fla_stub"):
        raise ValueError(f"unknown GDN backend {name!r}")
    _GDN_BACKEND["name"] = name
    return name


def expand_heads(x: torch.Tensor, rep: int, tiled: bool) -> torch.Tensor:
    """[B,T,Hk,D] -> [B,T,Hk*rep,D]. tiled: head t -> k group t % Hk (ggml_repeat); grouped: t -> t // rep."""
    if rep == 1:
        return x
    return x.repeat(1, 1, rep, 1) if tiled else x.repeat_interleave(rep, dim=2)


def delta_rule(q, k, v, g, beta):
    """q,k,v [B,T,H,D] (q,k already L2-normalised, v-head count), g/beta [B,T,H]. Returns [B,T,H,D]."""
    if _GDN_BACKEND["name"] == "fla_stub":
        # LOCAL emulation of the Triton/fla constraint (Pascal cannot run Triton): every tensor handed to the kernel must live on CUDA. The real
        # kernel raised "Pointer argument cannot be accessed from Triton (cpu tensor?)" on the H100 (Tanda 0, 2026-12-07); the math is the torch reference.
        for n, x in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)):
            if not x.is_cuda:
                raise ValueError(f"Pointer argument cannot be accessed from Triton (cpu tensor?) [fla_stub: {n} is on {x.device}]")
        return delta_net_chunked_torch(q, k, v, g, beta, chunk_size=64)
    if _GDN_BACKEND["name"] == "fla":
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        o, _ = chunk_gated_delta_rule(q=q, k=k, v=v, g=g.float(), beta=beta.to(q.dtype), initial_state=None,
                                      output_final_state=False, use_qk_l2norm_in_kernel=False)
        return o
    return delta_net_chunked_torch(q, k, v, g, beta, chunk_size=64)


# ------------------------------------------------------------------------------------------ names
QUANT_GDN = ("attn_qkv", "attn_gate", "ssm_out")
QUANT_ATT = ("attn_q", "attn_k", "attn_v", "attn_output")
QUANT_FFN = ("ffn_gate", "ffn_up", "ffn_down")
F32_COMMON = ("attn_norm", "post_attention_norm")
F32_GDN = ("ssm_alpha", "ssm_beta", "ssm_dt_bias", "ssm_a", "ssm_conv1d", "ssm_norm")
F32_ATT = ("attn_q_norm", "attn_k_norm")
_GGUF_SUFFIX = {"ssm_dt_bias": "ssm_dt.bias", "ssm_a": "ssm_a", "ssm_conv1d": "ssm_conv1d.weight"}


def gguf_name(il: int | None, attr: str) -> str:
    base = _GGUF_SUFFIX.get(attr, attr + ".weight")
    return base if il is None else f"blk.{il}.{base}"


class Block(nn.Module):
    def __init__(self, il: int, cfg: Qwen35Config, make_lin, f32_param, fold: FoldSpec | None):
        super().__init__()
        self.il, self.cfg, self.fold = il, cfg, fold
        H, FF, hd = cfg.n_embd, cfg.n_ff, cfg.head_dim
        self.recurrent = cfg.is_recurrent(il)
        for n in F32_COMMON:
            setattr(self, n, f32_param((H,)))
        if self.recurrent:
            nv, dv = cfg.ssm_dt_rank, cfg.ssm_state
            qkv = 2 * cfg.ssm_groups * cfg.ssm_state + nv * dv
            self.attn_qkv = make_lin(qkv, H)
            self.attn_gate = make_lin(nv * dv, H)
            self.ssm_out = make_lin(H, nv * dv)
            self.ssm_alpha = f32_param((nv, H))
            self.ssm_beta = f32_param((nv, H))
            self.ssm_dt_bias = f32_param((nv,))
            self.ssm_a = f32_param((nv,))
            self.ssm_conv1d = f32_param((qkv, cfg.ssm_conv))
            self.ssm_norm = f32_param((dv,))
        else:
            self.attn_q = make_lin(cfg.n_head * hd * 2, H)
            self.attn_k = make_lin(cfg.n_head_kv * hd, H)
            self.attn_v = make_lin(cfg.n_head_kv * hd, H)
            self.attn_output = make_lin(H, cfg.n_head * hd)
            self.attn_q_norm = f32_param((hd,))
            self.attn_k_norm = f32_param((hd,))
        self.ffn_gate = make_lin(FF, H)
        self.ffn_up = make_lin(FF, H)
        self.ffn_down = make_lin(H, FF)

    def _rot(self, x: torch.Tensor) -> torch.Tensor:
        return self.fold.fold(x) if self.fold is not None else x

    def _gdn(self, cur: torch.Tensor, cur_r: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        B, T, _ = cur.shape
        qkv = self.attn_qkv(cur_r)
        z = self.attn_gate(cur_r)
        curf = cur.float()
        beta = torch.sigmoid(F.linear(curf, self.ssm_beta))
        alpha = F.linear(curf, self.ssm_alpha)
        g = F.softplus(alpha + self.ssm_dt_bias) * self.ssm_a
        qkv_p = F.pad(qkv.float().transpose(1, 2), (cfg.ssm_conv - 1, 0))
        conv = F.silu(F.conv1d(qkv_p, self.ssm_conv1d[:, None, :], groups=qkv.shape[-1]).transpose(1, 2)).to(cur.dtype)
        kd = cfg.ssm_state * cfg.ssm_groups
        vd = cfg.ssm_state * cfg.ssm_dt_rank
        q, k, v = torch.split(conv, [kd, kd, vd], dim=-1)
        q = q.reshape(B, T, cfg.ssm_groups, cfg.ssm_state)
        k = k.reshape(B, T, cfg.ssm_groups, cfg.ssm_state)
        v = v.reshape(B, T, cfg.ssm_dt_rank, cfg.ssm_state)
        q = q / q.float().norm(dim=-1, keepdim=True).clamp(min=cfg.rms_eps).to(q.dtype)
        k = k / k.float().norm(dim=-1, keepdim=True).clamp(min=cfg.rms_eps).to(k.dtype)
        rep = cfg.ssm_dt_rank // cfg.ssm_groups
        q = expand_heads(q, rep, cfg.v_tiled)
        k = expand_heads(k, rep, cfg.v_tiled)
        o = delta_rule(q, k, v, g, beta)
        normed = rms_norm(o.float(), self.ssm_norm, cfg.rms_eps)
        zz = z.reshape(B, T, cfg.ssm_dt_rank, cfg.ssm_state).float()
        return (normed * F.silu(zz)).reshape(B, T, vd).to(cur.dtype)

    def _attn(self, cur_r: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        B, T, _ = cur_r.shape
        hd = cfg.head_dim
        qf = self.attn_q(cur_r).view(B, T, cfg.n_head, 2, hd)
        q, gate = qf[:, :, :, 0, :], qf[:, :, :, 1, :].reshape(B, T, cfg.n_head * hd)
        k = self.attn_k(cur_r).view(B, T, cfg.n_head_kv, hd)
        v = self.attn_v(cur_r).view(B, T, cfg.n_head_kv, hd)
        q = apply_partial_neox_rope(rms_norm(q, self.attn_q_norm, cfg.rms_eps), cos[:T], sin[:T])
        k = apply_partial_neox_rope(rms_norm(k, self.attn_k_norm, cfg.rms_eps), cos[:T], sin[:T])
        n_rep = cfg.n_head // cfg.n_head_kv
        kp = k.repeat_interleave(n_rep, dim=2).permute(0, 2, 1, 3)
        vp = v.repeat_interleave(n_rep, dim=2).permute(0, 2, 1, 3)
        o = F.scaled_dot_product_attention(q.permute(0, 2, 1, 3), kp, vp, is_causal=True)
        pre = o.permute(0, 2, 1, 3).reshape(B, T, cfg.n_head * hd)
        return pre * torch.sigmoid(gate)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        eps = self.cfg.rms_eps
        cur = rms_norm(x, self.attn_norm, eps)
        cur_r = self._rot(cur)
        if self.recurrent:
            h = x + self.ssm_out(self._rot(self._gdn(cur, cur_r)))
        else:
            h = x + self.attn_output(self._rot(self._attn(cur_r, cos, sin)))
        c2 = rms_norm(h, self.post_attention_norm, eps)
        c2r = self._rot(c2)
        inter = F.silu(self.ffn_gate(c2r)) * self.ffn_up(c2r)
        return h + self.ffn_down(self._rot(inter))


class HybridLM(nn.Module):
    """Qwen3.5 hybrid LM in GGUF layout. student=True -> rotated ternary modules; False -> plain teacher."""

    def __init__(self, cfg: Qwen35Config, vocab: int, student: bool, fold: FoldSpec | None = None,
                 grid: str = "bf16", dtype: torch.dtype = torch.bfloat16, group: int = GROUP):
        super().__init__()
        assert (fold is not None) == student, "student needs a FoldSpec, teacher must not have one"
        self.cfg, self.vocab, self.student, self.fold, self.grid, self.dtype, self.group = cfg, vocab, student, fold, grid, dtype, group
        self.ckpt = False
        self._rope: dict = {}
        if student:
            make_lin = lambda o, i: RotTernaryLinear(o, i, group, grid)  # noqa: E731
            f32 = lambda shape: nn.Parameter(torch.zeros(*shape))  # noqa: E731
            self.token_embd = RotTernaryLinear(vocab, cfg.n_embd, group, grid)
        else:
            make_lin = lambda o, i: PlainLinear(o, i, dtype)  # noqa: E731
            f32 = lambda shape: nn.Parameter(torch.zeros(*shape), requires_grad=False)  # noqa: E731
            self.token_embd = PlainLinear(vocab, cfg.n_embd, dtype)
        self.output_norm = f32((cfg.n_embd,))
        self.blocks = nn.ModuleList([Block(il, cfg, make_lin, f32, fold) for il in range(cfg.n_layers)])

    def _cos_sin(self, T: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (T, str(device))
        if key not in self._rope:
            self._rope[key] = rope_cache(T, self.cfg.rot_dim, self.cfg.freq_base, device)
        return self._rope[key]

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (h_head_in [B,T,H] in the head's basis, head weight [V,H] in compute dtype).
        logits = F.linear(h_head_in, head_weight)."""
        if self.student:
            emb = self.token_embd.effective()                        # [V,H] fp32, rotated basis, exact levels
            x = self.fold.unfold_rows(emb[ids]).to(self.dtype)
            head_w = emb.to(self.dtype)
        else:
            head_w = self.token_embd.weight.to(self.dtype)
            x = head_w[ids]
        cos, sin = self._cos_sin(ids.shape[1], ids.device)
        for blk in self.blocks:
            if self.ckpt and torch.is_grad_enabled():
                x = checkpoint(blk, x, cos, sin, use_reentrant=False, preserve_rng_state=False)
            else:
                x = blk(x, cos, sin)
        h = rms_norm(x, self.output_norm, self.cfg.rms_eps)
        if self.student:
            h = self.fold.fold(h)
        return h, head_w

    # ---- GGUF-name views
    def named_gguf_tensors(self) -> Iterator[tuple[str, str, object]]:
        """(gguf name, 'quant'|'f32', module-or-parameter). quant modules expose .weight (+ .d for the student)."""
        yield "token_embd.weight", "quant", self.token_embd
        yield "output_norm.weight", "f32", self.output_norm
        for il, b in enumerate(self.blocks):
            names = list(F32_COMMON)
            names += list(QUANT_GDN) + list(F32_GDN) if b.recurrent else list(QUANT_ATT) + list(F32_ATT)
            names += list(QUANT_FFN)
            for n in names:
                obj = getattr(b, n)
                yield gguf_name(il, n), ("quant" if isinstance(obj, nn.Module) else "f32"), obj


def set_checkpointing(model: HybridLM, on: bool) -> None:
    model.ckpt = bool(on)


# ------------------------------------------------------------------------------------------ GGUF loading
def read_prism_signs(store: GGUFTensorStore) -> tuple[int, dict[int, np.ndarray], list[str]]:
    kv = {k: v for k, _, v in store.hdr["kv"]}
    block = int(kv["prism.hadamard.block_size"])
    widths = np.frombuffer(kv["prism.hadamard.sign_widths"][1], dtype="<i4")
    vals = np.frombuffer(kv["prism.hadamard.sign_values"][1], dtype="<i4")
    assert int(vals.size) == int(widths.sum()), "sign_values length != sum(sign_widths)"
    signs, off = {}, 0
    for w in widths.tolist():
        signs[int(w)] = vals[off:off + w].astype(np.float32)
        off += w
    names = [b.decode("utf-8") for b in kv["prism.hadamard.weight_names"][1]]
    return block, signs, names


def model_dims(store: GGUFTensorStore, v_order: str = "auto") -> tuple[Qwen35Config, int]:
    cfg = Qwen35Config(store.meta, v_order=v_order)
    vocab = int(store.by_name["token_embd.weight"]["dims"][1])
    assert "output.weight" not in store.by_name, "tied_output=True requires no output.weight"
    return cfg, vocab


def _t32(store: GGUFTensorStore, name: str) -> torch.Tensor:
    return torch.from_numpy(np.array(store.get_numpy(name), dtype=np.float32, copy=True))


def load_teacher(gguf_path: Path, v_order: str = "auto", dtype: torch.dtype = torch.bfloat16, device="cpu") -> HybridLM:
    """Frozen teacher from the UN-rotated F16 GGUF (converted from the BF16 checkpoint). Linears are cast to `dtype`."""
    store = GGUFTensorStore(Path(gguf_path))
    try:
        cfg, vocab = model_dims(store, v_order)
        m = HybridLM(cfg, vocab, student=False, dtype=dtype)
        with torch.no_grad():
            for name, kind, obj in m.named_gguf_tensors():
                t = _t32(store, name)
                if kind == "quant":
                    obj.weight.copy_(t.to(dtype))
                else:
                    obj.copy_(t)
    finally:
        store.close()
    m.eval().requires_grad_(False)
    return m.to(device)


def load_student(gguf_path: Path, v_order: str = "auto", grid: str = "bf16", dtype: torch.dtype = torch.bfloat16,
                 device="cpu") -> tuple[HybridLM, dict]:
    """Warm start from the N3A-1 rotated/snapped GGUF (F16 file whose groups are exactly {-d,0,+d}).
    latent = stored weights, d_g = group amax projected on `grid`. Returns (student, init_stats)."""
    store = GGUFTensorStore(Path(gguf_path))
    try:
        cfg, vocab = model_dims(store, v_order)
        block, signs, wnames = read_prism_signs(store)
        assert block == BLOCK, f"block_size {block} != {BLOCK}"
        fold = FoldSpec(signs, block)
        m = HybridLM(cfg, vocab, student=True, fold=fold, grid=grid, dtype=dtype)
        st = {"tensors": 0, "groups": 0, "empty_groups": 0, "off_level_groups": 0, "nonzero_frac_sum": 0.0, "grid_rel_err_max": 0.0}
        with torch.no_grad():
            for name, kind, obj in m.named_gguf_tensors():
                t = _t32(store, name)
                if kind == "f32":
                    obj.copy_(t)
                    continue
                out_f, in_f = t.shape
                g = t.view(out_f, in_f // GROUP, GROUP)
                amax = g.abs().amax(-1)
                pos = amax[amax > 0]
                fill = float(pos.median()) if pos.numel() else 1e-3
                d0 = torch.where(amax > 0, amax, torch.full_like(amax, fill))
                dr = grid_scale(d0, grid)
                lev_ok = ((g.abs() == amax[..., None]) | (g == 0)).all(-1)
                st["tensors"] += 1
                st["groups"] += int(amax.numel())
                st["empty_groups"] += int((amax == 0).sum())
                st["off_level_groups"] += int((~lev_ok).sum())
                st["grid_rel_err_max"] = max(st["grid_rel_err_max"], float(((dr - d0).abs() / d0).max()))
                obj.weight.copy_(t)
                obj.d.copy_(d0)
    finally:
        store.close()
    return m.to(device), {**st, "v_tiled": bool(cfg.v_tiled), "grid": grid, "n_layers": cfg.n_layers}


def ternary_stats(m: HybridLM) -> dict:
    nz = tot = 0
    for _, kind, obj in m.named_gguf_tensors():
        if kind == "quant":
            q, _ = obj.levels()
            nz += int((q != 0).sum())
            tot += q.numel()
    return {"nonzero_frac": nz / max(1, tot), "n_ternary": tot}


# ------------------------------------------------------------------------------------------ V-head layout utility (tests)
def v_head_perm(n_k: int, n_v: int) -> np.ndarray:
    """perm[t] = grouped head index that sits at tiled position t (t -> r = t // n_k, kh = t % n_k, grouped = kh*rep + r)."""
    rep = n_v // n_k
    t = np.arange(n_v)
    return (t % n_k) * rep + t // n_k


@torch.no_grad()
def permute_v_heads_grouped_to_tiled(m: HybridLM) -> None:
    """Re-order the V-head dimension of every GDN layer of an UN-rotated TEACHER from grouped to tiled storage
    (what the llama.cpp converter does when linear V heads != K heads). A tiled-forward model on the permuted
    weights must equal the grouped-forward model on the original weights (tested in verify_offline)."""
    assert not m.student
    cfg = m.cfg
    nk, nv, dv = cfg.ssm_groups, cfg.ssm_dt_rank, cfg.ssm_state
    perm = torch.from_numpy(v_head_perm(nk, nv))
    rows = (perm[:, None] * dv + torch.arange(dv)[None, :]).reshape(-1)        # within a V block [nv*dv]
    off = 2 * nk * cfg.ssm_state
    for b in m.blocks:
        if not b.recurrent:
            continue
        b.attn_qkv.weight[off:] = b.attn_qkv.weight[off:][rows].clone()
        b.attn_gate.weight.copy_(b.attn_gate.weight[rows].clone())
        b.ssm_out.weight.copy_(b.ssm_out.weight[:, rows].clone())
        for n in ("ssm_alpha", "ssm_beta"):
            getattr(b, n).copy_(getattr(b, n)[perm].clone())
        for n in ("ssm_dt_bias", "ssm_a"):
            getattr(b, n).copy_(getattr(b, n)[perm].clone())
        b.ssm_conv1d[off:] = b.ssm_conv1d[off:][rows].clone()


# ------------------------------------------------------------------------------------------ parameter groups
GROUPS = ("scales", "latent", "embd", "norms", "ssm")


def param_groups(m: HybridLM, train_ssm_misc: bool = False, embd_mode: str = "full") -> dict[str, list[tuple[str, nn.Parameter]]]:
    """Trainable groups. scales = every d_g (incl. token_embd's); latent = projection latents; embd = tied token_embd latent
    (embd_mode 'scales' freezes it, saving 8 B/param of grad+Adam state); norms = all RMSNorm weights;
    ssm = ssm_alpha/ssm_beta (+ dt_bias, ssm_a, conv1d when train_ssm_misc). Everything else is frozen."""
    assert m.student and embd_mode in ("full", "scales")
    out: dict[str, list] = {g: [] for g in GROUPS}
    for p in m.parameters():
        p.requires_grad_(False)
    for name, kind, obj in m.named_gguf_tensors():
        if kind == "quant":
            g = "embd" if name == "token_embd.weight" else "latent"
            out["scales"].append((name + ":d", obj.d))
            if not (g == "embd" and embd_mode == "scales"):
                out[g].append((name, obj.weight))
        else:
            if "norm" in name:
                out["norms"].append((name, obj))
            elif any(s in name for s in ("ssm_alpha", "ssm_beta")):
                out["ssm"].append((name, obj))
            elif train_ssm_misc and any(s in name for s in ("ssm_dt", "ssm_a", "ssm_conv1d")):
                out["ssm"].append((name, obj))
    for ps in out.values():
        for _, p in ps:
            p.requires_grad_(True)
    return out


def model_to_pack(m: HybridLM) -> dict[str, torch.Tensor]:
    """Compact export pack: `<name>.q` int8 levels, `<name>.d` fp16 exact scales, fp32 for the rest."""
    pack: dict[str, torch.Tensor] = {}
    for name, kind, obj in m.named_gguf_tensors():
        if kind == "quant":
            q, dr = obj.levels()
            d16 = dr.half()
            assert torch.equal(d16.float(), dr), f"{name}: scale grid is not exactly fp16"
            pack[name + ".q"] = q.cpu().contiguous()
            pack[name + ".d"] = d16.cpu().contiguous()
        else:
            pack[name] = obj.detach().float().cpu().contiguous()
    return pack


# ------------------------------------------------------------------------------------------ recompute-safe monitoring hook
class ActStats:
    """Forward hook storing per-block output RMS. Recompute-safe: it OVERWRITES a dict slot (idempotent), so a
    second call during activation-checkpoint recomputation changes nothing. (An append-style hook would double count.)"""

    def __init__(self, model: HybridLM):
        self.rms: dict[int, float] = {}
        self.calls = 0
        self.handles = [b.register_forward_hook(self._mk(i)) for i, b in enumerate(model.blocks)]

    def _mk(self, il: int):
        def hook(_mod, _args, out):
            self.calls += 1
            self.rms[il] = float(out.detach().float().pow(2).mean().sqrt())
        return hook

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


# ------------------------------------------------------------------------------------------ losses (chunked over vocab)
def _chunk_terms(hs, Ws, ht, Wt, y, temperature: float):
    """Sum over valid rows of reverse KL(student||teacher) at temperature T and of CE. Logits live only inside the chunk."""
    ls = F.linear(hs, Ws).float()
    with torch.no_grad():
        lt = F.linear(ht, Wt).float()
        lpt = F.log_softmax(lt / temperature, dim=-1)
    lps = F.log_softmax(ls / temperature, dim=-1)
    valid = (y != -100).to(ls.dtype)
    kl = ((lps.exp() * (lps - lpt)).sum(-1) * valid).sum()
    ce = F.cross_entropy(ls, y, reduction="sum", ignore_index=-100)
    return kl, ce


def chunked_kl_ce(hs, Ws, ht, Wt, labels, temperature: float = 2.0, chunk: int = 512, grad_ckpt: bool = True):
    """hs/ht: [N,H] head inputs (student/teacher basis); Ws/Wt: [V,H]; labels [N] (-100 = ignore).
    Returns (kl_mean, ce_mean) over valid rows. Full [N,V] logits are never materialised; with grad_ckpt each chunk's
    logits are recomputed in backward."""
    n_valid = (labels != -100).sum().clamp_min(1)
    kl = hs.new_zeros((), dtype=torch.float32)
    ce = hs.new_zeros((), dtype=torch.float32)
    for s in range(0, hs.shape[0], chunk):
        e = s + chunk
        if grad_ckpt and torch.is_grad_enabled() and hs.requires_grad:
            k, c = checkpoint(_chunk_terms, hs[s:e], Ws, ht[s:e], Wt, labels[s:e], temperature, use_reentrant=False,
                              preserve_rng_state=False)
        else:
            k, c = _chunk_terms(hs[s:e], Ws, ht[s:e], Wt, labels[s:e], temperature)
        kl, ce = kl + k, ce + c
    return kl / n_valid, ce / n_valid


def kl_ce_loss(hs, Ws, ht, Wt, labels, temperature: float = 2.0, kl_weight: float = 0.85, chunk: int = 512):
    """loss = 0.85 * T^2 * KL(student||teacher) + 0.15 * CE (T applied to both distributions)."""
    kl, ce = chunked_kl_ce(hs, Ws, ht, Wt, labels, temperature, chunk)
    return kl_weight * temperature ** 2 * kl + (1.0 - kl_weight) * ce, kl, ce


def full_kl_ce_reference(hs, Ws, ht, Wt, labels, temperature: float = 2.0):
    """Unchunked reference (small vocab only) used by verify_offline."""
    ls = F.linear(hs, Ws).float()
    lt = F.linear(ht, Wt).float()
    valid = labels != -100
    lps = F.log_softmax(ls / temperature, -1)
    lpt = F.log_softmax(lt / temperature, -1)
    kl = (lps.exp() * (lps - lpt)).sum(-1)[valid].mean()
    ce = F.cross_entropy(ls[valid], labels[valid])
    return kl, ce


@torch.no_grad()
def chunked_eval_terms(hs, Ws, ht, Wt, labels, chunk: int = 512) -> dict[str, float]:
    """Sums for eval at T=1: nll (student), reverse KL(s||t), forward KL(t||s) (the llama-perplexity KLD direction), count."""
    nll = kls = klf = 0.0
    n = int((labels != -100).sum())
    for s in range(0, hs.shape[0], chunk):
        e = s + chunk
        ls = F.log_softmax(F.linear(hs[s:e], Ws).float(), -1)
        lt = F.log_softmax(F.linear(ht[s:e], Wt).float(), -1)
        y = labels[s:e]
        valid = (y != -100)
        if not bool(valid.any()):
            continue
        ls, lt, y = ls[valid], lt[valid], y[valid]
        nll += float(-ls.gather(1, y[:, None]).sum())
        kls += float((ls.exp() * (ls - lt)).sum())
        klf += float((lt.exp() * (lt - ls)).sum())
    return {"nll": nll, "kl_s_t": kls, "kl_t_s": klf, "n": n}
