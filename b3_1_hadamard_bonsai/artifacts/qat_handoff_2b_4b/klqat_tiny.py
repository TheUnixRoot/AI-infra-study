#!/usr/bin/env python3
"""Tiny random-weight Qwen3.5-style GGUF fixtures (CPU, seconds, < 100 MiB) for Gate 0 and verify_offline.

Dims keep every folded input width a multiple of 512 (hidden 512, v_inner 512, n_head*head_dim 512, ffn 1024) so the REAL
Hadamard block 512 and g128 groups are exercised. `v_heads != k_heads` gives the 4B-like (tiled vs grouped) case.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from klqat_paths import ensure_paths  # noqa: E402

SCRIPT_DIR = ensure_paths()

import n3a1_config  # noqa: E402

REAL_VOCAB = 248320


@dataclass(frozen=True)
class TinyDims:
    hidden: int = 512
    ffn: int = 1024
    n_layers: int = 2          # interval 2 -> layer 0 = GDN, layer 1 = full attention
    interval: int = 2
    n_head: int = 4
    n_head_kv: int = 2
    head_dim: int = 128
    rot_dim: int = 32
    k_heads: int = 2
    v_heads: int = 4
    ssm_dim: int = 128
    conv: int = 4
    vocab: int = 1024


def _tokens() -> list[str]:
    toks = [f"<t{i}>" for i in range(REAL_VOCAB)]
    for tid, text in n3a1_config.SPECIAL_TOKENS.items():
        toks[tid] = text
    return toks


def make_tiny_gguf(path: Path, dims: TinyDims = TinyDims(), seed: int = 0) -> Path:
    """UN-rotated F16/F32 GGUF with the exact tensor names/layout of the real Qwen3.5 GGUF (tied output)."""
    import gguf

    rng = np.random.default_rng(seed)
    d = dims
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(path), "qwen35")
    u32 = {
        "qwen35.block_count": d.n_layers, "qwen35.embedding_length": d.hidden, "qwen35.feed_forward_length": d.ffn,
        "qwen35.attention.head_count": d.n_head, "qwen35.attention.head_count_kv": d.n_head_kv,
        "qwen35.attention.key_length": d.head_dim, "qwen35.rope.dimension_count": d.rot_dim,
        "qwen35.ssm.conv_kernel": d.conv, "qwen35.ssm.state_size": d.ssm_dim, "qwen35.ssm.group_count": d.k_heads,
        "qwen35.ssm.time_step_rank": d.v_heads, "qwen35.full_attention_interval": d.interval,
    }
    for k, v in u32.items():
        w.add_uint32(k, int(v))
    w.add_float32("qwen35.rope.freq_base", 10000.0)
    w.add_float32("qwen35.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_array("tokenizer.ggml.tokens", _tokens())

    def lin(o, i, std=0.04):
        return (rng.standard_normal((o, i)) * std).astype(np.float16)

    def norm(n):
        return (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    w.add_tensor("token_embd.weight", lin(d.vocab, d.hidden, 0.1))
    w.add_tensor("output_norm.weight", norm(d.hidden))
    qkv = 2 * d.k_heads * d.ssm_dim + d.v_heads * d.ssm_dim
    vin = d.v_heads * d.ssm_dim
    for il in range(d.n_layers):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", norm(d.hidden))
        w.add_tensor(p + "post_attention_norm.weight", norm(d.hidden))
        if (il + 1) % d.interval != 0:
            w.add_tensor(p + "attn_qkv.weight", lin(qkv, d.hidden))
            w.add_tensor(p + "attn_gate.weight", lin(vin, d.hidden))
            w.add_tensor(p + "ssm_out.weight", lin(d.hidden, vin))
            w.add_tensor(p + "ssm_alpha.weight", lin(d.v_heads, d.hidden, 0.05).astype(np.float32))   # F32 like the real GGUF
            w.add_tensor(p + "ssm_beta.weight", lin(d.v_heads, d.hidden, 0.05).astype(np.float32))
            w.add_tensor(p + "ssm_dt.bias", (0.1 * rng.standard_normal(d.v_heads)).astype(np.float32))
            w.add_tensor(p + "ssm_a", (-np.exp(rng.uniform(0.0, 1.5, d.v_heads))).astype(np.float32))
            w.add_tensor(p + "ssm_conv1d.weight", (0.3 * rng.standard_normal((qkv, d.conv))).astype(np.float32))
            w.add_tensor(p + "ssm_norm.weight", norm(d.ssm_dim))
        else:
            w.add_tensor(p + "attn_q.weight", lin(d.n_head * d.head_dim * 2, d.hidden))
            w.add_tensor(p + "attn_k.weight", lin(d.n_head_kv * d.head_dim, d.hidden))
            w.add_tensor(p + "attn_v.weight", lin(d.n_head_kv * d.head_dim, d.hidden))
            w.add_tensor(p + "attn_output.weight", lin(d.hidden, d.n_head * d.head_dim))
            w.add_tensor(p + "attn_q_norm.weight", norm(d.head_dim))
            w.add_tensor(p + "attn_k_norm.weight", norm(d.head_dim))
        w.add_tensor(p + "ffn_gate.weight", lin(d.ffn, d.hidden))
        w.add_tensor(p + "ffn_up.weight", lin(d.ffn, d.hidden))
        w.add_tensor(p + "ffn_down.weight", lin(d.hidden, d.ffn))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def make_tiny_rotated_template(orig: Path, out: Path, seed: int = 7) -> Path:
    """N3A-1-shaped file: Hadamard(512) + explicit signs + TWN-snapped g128 groups, prism.hadamard v2 metadata
    (stand-in for the real GPTQ file; same on-disk structure)."""
    from make_bonsai_ablation import build_ablation_gguf

    build_ablation_gguf(Path(orig), Path(out), mode="n2", block_size=n3a1_config.HADAMARD_BLOCK, seed=seed,
                        tie_embd=True, snap="twn")
    return Path(out)


def tiny_ids(vocab: int, rows: int, length: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, vocab, size=(rows, length), dtype=np.int64)
