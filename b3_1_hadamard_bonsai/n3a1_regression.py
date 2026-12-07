#!/usr/bin/env python3
"""Deterministic CPU fingerprints of the validated 2B N3A-1 numeric path.

`compute_fingerprint()` returns sha256 digests of
  * the source text of the numeric core functions in `gptq_ternary.py`, and
  * their outputs on seeded synthetic tensors (CPU, float32).
The golden values stored in `tests/test_n3a1_qat_handoff.py` were captured from the
UNMODIFIED `gptq_ternary.py` (before the `--model-size` parametrisation), so the test
proves that the default `2b` numeric path is byte-for-byte unchanged.

Run: python b3_1_hadamard_bonsai/n3a1_regression.py   (prints JSON, < 10 s, CPU only)
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gptq_ternary as gt  # noqa: E402
from make_bonsai_ablation import sylvester_hadamard  # noqa: E402

CORE_FUNCTIONS = (
    "snap_twn_block_torch",
    "prepare_hessian_cholesky",
    "solve_asymmetric_target",
    "precompute_static_scales_n3a",
    "refine_global_scales_n3a",
    "gptq_ternary_weight",
    "gptq_ternary_weight_n3a",
    "transform_x_to_had",
    "rms_norm",
    "apply_partial_neox_rope",
    "delta_net_chunked_torch",
    "write_gguf_from_dict",
)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _tensor_bytes(t: torch.Tensor) -> bytes:
    return t.detach().to(torch.float32).contiguous().numpy().tobytes()


def source_digests() -> dict[str, str]:
    return {n: _sha(inspect.getsource(getattr(gt, n)).encode("utf-8")) for n in CORE_FUNCTIONS}


def tiny_gdn_weights(n_embd: int, n_k: int, n_v: int, d: int, conv: int, seed: int) -> dict[str, torch.Tensor]:
    """Random GatedDeltaNet weights in HF/grouped V-head order."""
    g = torch.Generator().manual_seed(seed)

    def r(*shape: int, scale: float = 0.2) -> torch.Tensor:
        return torch.randn(*shape, generator=g) * scale

    qkv_dim = 2 * n_k * d + n_v * d
    return {
        "attn_qkv.weight": r(qkv_dim, n_embd),
        "attn_gate.weight": r(n_v * d, n_embd),
        "ssm_beta.weight": r(n_v, n_embd),
        "ssm_alpha.weight": r(n_v, n_embd),
        "ssm_dt.bias": r(n_v, scale=0.5),
        "ssm_a": -torch.rand(n_v, generator=g) - 0.1,
        "ssm_conv1d.weight": r(qkv_dim, conv),
        "ssm_norm.weight": 1.0 + r(d, scale=0.05),
    }


def make_cfg(n_embd: int, n_k: int, n_v: int, d: int, conv: int) -> "gt.Qwen35Config":
    meta = {
        "qwen35.block_count": 4, "qwen35.embedding_length": n_embd, "qwen35.feed_forward_length": 4 * n_embd,
        "qwen35.attention.head_count": 2, "qwen35.attention.head_count_kv": 1, "qwen35.attention.key_length": d,
        "qwen35.rope.dimension_count": d // 2, "qwen35.rope.freq_base": 10000.0,
        "qwen35.attention.layer_norm_rms_epsilon": 1e-6, "qwen35.ssm.conv_kernel": conv,
        "qwen35.ssm.state_size": d, "qwen35.ssm.group_count": n_k, "qwen35.ssm.time_step_rank": n_v,
        "qwen35.full_attention_interval": 4,
    }
    return gt.Qwen35Config(meta)


def compute_fingerprint() -> dict[str, object]:
    torch.manual_seed(1234)
    W = torch.randn(16, 256) * 0.05
    X = torch.randn(256, 256) * torch.linspace(0.5, 2.0, 256)[None, :]
    H = X.T @ X
    out: dict[str, str] = {}

    out["snap_twn"] = _sha(_tensor_bytes(gt.snap_twn_block_torch(W.reshape(-1, 128))))
    out["gptq_n3a1"] = _sha(_tensor_bytes(gt.gptq_ternary_weight_n3a(W, H, 256, group_size=128, damp_pct=0.01)))
    out["gptq_n3a2"] = _sha(_tensor_bytes(gt.gptq_ternary_weight_n3a(
        W, H, 256, group_size=128, damp_pct=0.01, actorder=True, refine_scales=True)))
    out["asym_target"] = _sha(_tensor_bytes(gt.solve_asymmetric_target(H, 0.9 * H + 0.1 * torch.eye(256), 0.08)))

    # Hadamard fold (same arithmetic as fold_w_gpu in run_gptq_n3a_pipeline), B=512, width=1024.
    B = 512
    Wf = torch.randn(4, 1024) * 0.05
    signs = torch.from_numpy(np.random.default_rng(42).choice(np.array([-1, 1], dtype=np.int32), size=1024).astype(np.float32))
    Hh = torch.from_numpy(sylvester_hadamard(B))
    folded = ((Wf * signs[None, :]).view(-1, B) @ Hh).view_as(Wf)
    out["hadamard_fold"] = _sha(_tensor_bytes(folded))

    # GatedDeltaNet core with n_k == n_v (the 2B situation: no V-head repeat).
    cfg = make_cfg(n_embd=32, n_k=2, n_v=2, d=16, conv=4)
    w = tiny_gdn_weights(32, 2, 2, 16, 4, seed=7)
    cur = torch.randn(1, 8, 32, generator=torch.Generator().manual_seed(9))
    cos, sin = gt.rope_cache(8, cfg.rot_dim, cfg.freq_base, torch.device("cpu"))
    out["gdn_core_nk_eq_nv"] = _sha(_tensor_bytes(gt.compute_attn_core(0, cur, cfg, w, cos, sin)))
    return {"torch": torch.__version__.split("+")[0], "source": source_digests(), "outputs": out}


if __name__ == "__main__":
    print(json.dumps(compute_fingerprint(), indent=2, sort_keys=True))
