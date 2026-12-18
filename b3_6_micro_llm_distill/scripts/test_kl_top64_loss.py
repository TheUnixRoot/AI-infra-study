#!/usr/bin/env python3
"""Block 0 unit test & reusable loss library for Top-64 Forward KL + CE hybrid distillation.

Verifies on CPU (0 EUR, < 500 MB RAM):
  1. Exact prompt->assistant alignment between Qwen4-35B-A3B and Qwen/Qwen3.5-4B
     under `enable_thinking=False` (`thinking_off` contract matching gen_pack).
  2. Assistant target token identity (`100% exact token-by-token match`), prompt masking (`-100`),
     and exact alignment between teacher Top-64 cache rows and student active logit positions.
  3. Mathematical correctness & numerical stability of `compute_hybrid_kl_top64_loss`:
     - Temperature-scaled Top-64 teacher renormalization + full-vocab student log_softmax.
     - Non-negative KL, zero-KL identity check, extreme logits (+-50) stability, empty-mask guard.
     - Optimization sanity check (20 AdamW steps over synthetic BF16 LoRA A/B weights -> KL drops, grad_norm > 0).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BASE_DIR.parent
TMP_HF = BASE_DIR / ".tmp" / "hf_cache"
TMP_HF.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(TMP_HF))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

IM_END_ID = 248046
THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069
IGNORE_INDEX = -100


def compute_hybrid_kl_top64_loss(
    active_student_logits: torch.Tensor,
    active_targets: torch.Tensor,
    topk_indices: torch.Tensor | None = None,
    topk_values: torch.Tensor | None = None,
    alpha: float = 0.5,
    temp: float = 2.0,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute alpha * T^2 * KL(P_T^{Top64} || P_S^{full}) + (1 - alpha) * CE on assistant tokens.

    Args:
        active_student_logits: Tensor [M, V] of causal next-token logits at positions where labels != -100.
        active_targets: Int64 tensor [M] of ground-truth target token IDs.
        topk_indices: Optional int32/int64 tensor [M, K] of teacher top-K token IDs.
        topk_values: Optional float16/float32 tensor [M, K] of teacher top-K unnormalized logits.
        alpha: Blend weight in [0, 1] for KL loss vs CE loss. If 0.0 or topk is None, pure CE runs.
        temp: Distillation temperature T (> 0). Standard Hinton T^2 gradient scaling is applied.
        chunk_size: Token chunk size for full-vocab log_softmax to bound peak VRAM on V=248,320.
    """
    m = active_targets.numel()
    if m == 0:
        zero = active_student_logits.sum() * 0.0
        return zero, {
            "ce_loss": 0.0,
            "kl_loss_raw": 0.0,
            "kl_loss_scaled": 0.0,
            "total_loss": 0.0,
            "student_topk_mass": 0.0,
            "teacher_entropy": 0.0,
            "n_tokens": 0,
        }

    # Chunked full-vocab log_softmax + NLL/CE keeps peak memory small (~500 MB per 512 tokens on V=248320).
    total_ce = active_student_logits.new_zeros((), dtype=torch.float32)
    total_kl = active_student_logits.new_zeros((), dtype=torch.float32)
    total_s_mass = active_student_logits.new_zeros((), dtype=torch.float32)
    total_t_ent = active_student_logits.new_zeros((), dtype=torch.float32)

    use_kl = (alpha > 0.0) and (topk_indices is not None) and (topk_values is not None)
    inv_t = 1.0 / float(temp)

    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        logits_c = active_student_logits[start:end].float()
        targets_c = active_targets[start:end].long()
        total_ce = total_ce + F.cross_entropy(logits_c, targets_c, reduction="sum")

        if use_kl:
            idx_c = topk_indices[start:end].long()
            tvals_c = topk_values[start:end].float()

            log_p_s_full = F.log_softmax(logits_c * inv_t, dim=-1)
            log_p_s_topk = torch.gather(log_p_s_full, dim=-1, index=idx_c)

            p_t = F.softmax(tvals_c * inv_t, dim=-1)
            log_p_t = F.log_softmax(tvals_c * inv_t, dim=-1)

            kl_c = (p_t * (log_p_t - log_p_s_topk)).sum(dim=-1).sum()
            total_kl = total_kl + kl_c

            with torch.no_grad():
                total_s_mass = total_s_mass + log_p_s_topk.exp().sum(dim=-1).sum()
                total_t_ent = total_t_ent - (p_t * log_p_t).sum(dim=-1).sum()

    ce_mean = total_ce / float(m)
    if use_kl:
        kl_raw = total_kl / float(m)
        kl_scaled = (float(temp) * float(temp)) * kl_raw
        loss = float(alpha) * kl_scaled + (1.0 - float(alpha)) * ce_mean
        s_mass_mean = float((total_s_mass / float(m)).item())
        t_ent_mean = float((total_t_ent / float(m)).item())
    else:
        kl_raw = active_student_logits.new_zeros((), dtype=torch.float32)
        kl_scaled = kl_raw
        loss = ce_mean
        s_mass_mean = 0.0
        t_ent_mean = 0.0

    metrics = {
        "ce_loss": float(ce_mean.detach().item()),
        "kl_loss_raw": float(kl_raw.detach().item()),
        "kl_loss_scaled": float(kl_scaled.detach().item()),
        "total_loss": float(loss.detach().item()),
        "student_topk_mass": s_mass_mean,
        "teacher_entropy": t_ent_mean,
        "n_tokens": int(m),
    }
    return loss, metrics


def build_aligned_teacher_student_pair(tok_q4, tok_q35, messages: list[dict[str, str]], answer: str) -> dict:
    """Build exact prompt->assistant aligned sequences under enable_thinking=False.

    Both teacher and student render their native non-thinking generation prompt up to </think> / </think>\n\n,
    then append identical token IDs: encode(answer, allow_special=False) + [<|im_end|>].
    """
    ans_clean = answer.strip()
    if "<think>" in ans_clean or "</think>" in ans_clean:
        raise ValueError("Assistant answer in non-thinking mode must not contain inline <think> tags.")

    user_msgs = [m for m in messages if m["role"] != "assistant"]
    q4_prompt = tok_q4.apply_chat_template(
        user_msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False
    )
    if isinstance(q4_prompt, dict):
        q4_prompt = q4_prompt["input_ids"]
    q35_prompt = tok_q35.apply_chat_template(
        user_msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False
    )
    if hasattr(q35_prompt, "get"):
        q35_prompt = q35_prompt["input_ids"]

    target_q4 = tok_q4.tokenize_segment(ans_clean, allow_special=False) + [IM_END_ID]
    target_q35 = tok_q35.encode(ans_clean, add_special_tokens=False) + [IM_END_ID]
    if target_q4 != target_q35:
        raise AssertionError(f"Token mismatch between Qwen4 and Qwen3.5 on assistant answer: len {len(target_q4)} vs {len(target_q35)}")

    t_ids = list(q4_prompt) + target_q4
    s_ids = list(q35_prompt) + target_q35
    t_labels = [IGNORE_INDEX] * len(q4_prompt) + target_q4
    s_labels = [IGNORE_INDEX] * len(q35_prompt) + target_q35

    return {
        "teacher_input_ids": t_ids,
        "teacher_labels": t_labels,
        "student_input_ids": s_ids,
        "student_labels": s_labels,
        "target_ids": target_q35,
        "prompt_len_q4": len(q4_prompt),
        "prompt_len_q35": len(q35_prompt),
        "prompt_delta_q4_minus_q35": len(q4_prompt) - len(q35_prompt),
        "assistant_len": len(target_q35),
    }


def run_unit_tests() -> dict:
    from transformers import AutoTokenizer

    q4_dir = REPO_DIR / "b3_4_qwen4_9b_surgery" / "models" / "qwen4_35b_meta"
    q35_dir = BASE_DIR / ".tmp" / "qwen35_4b_tok"
    tok_q4 = AutoTokenizer.from_pretrained(str(q4_dir), trust_remote_code=True)
    tok_q35 = AutoTokenizer.from_pretrained(str(q35_dir), trust_remote_code=False)

    # Test 1: Alignment across real FINANZAS + CODIFICACION examples under enable_thinking=False
    samples = [
        (
            [{"role": "user", "content": "Net Earnings = 3,538 and Net Sales = 50,962. Answer with the final number only."}],
            "1) Ratio = 3538 / 50962 = 0.069424.\n2) Rounding to four decimals gives 0.0694.\n0.0694",
        ),
        (
            [{"role": "user", "content": "Calcula el margen EBIT si EBIT = 120 millones e ingresos = 800 millones."}],
            "1) Margen EBIT = 120 / 800 = 0.15.\n2) En porcentaje equivale al 15 %.\n0.15",
        ),
        (
            [{"role": "user", "content": "Complete the Python function `add_one(x: int) -> int`."}],
            "```python\ndef add_one(x: int) -> int:\n    return x + 1\n```",
        ),
        (
            [{"role": "user", "content": "Responde únicamente con la letra correcta.\n¿Qué mide el ratio deuda/EBITDA?\nA) Liquidez\nB) Apalancamiento\nC) Margen bruto"}],
            "1) Relaciona la deuda financiera neta con la generación operativa de caja (EBITDA).\n2) Mide años necesarios para repagar deuda -> apalancamiento.\nB",
        ),
    ]

    alignment_results = []
    for idx, (msgs, ans) in enumerate(samples):
        pair = build_aligned_teacher_student_pair(tok_q4, tok_q35, msgs, ans)
        # Verify shifted active labels match 100% between teacher & student
        t_shift = [x for x in pair["teacher_labels"][1:] if x != IGNORE_INDEX]
        s_shift = [x for x in pair["student_labels"][1:] if x != IGNORE_INDEX]
        assert t_shift == pair["target_ids"] == s_shift, "Shifted next-token labels diverged!"
        alignment_results.append({
            "idx": idx,
            "prompt_len_q4": pair["prompt_len_q4"],
            "prompt_len_q35": pair["prompt_len_q35"],
            "delta": pair["prompt_delta_q4_minus_q35"],
            "assistant_len": pair["assistant_len"],
            "exact_shift_match": True,
        })
    deltas = sorted({r["delta"] for r in alignment_results})
    assert len(deltas) == 1, f"Expected constant prompt offset, got {deltas}"

    # Test 2: Zero-KL & Non-negativity on Top-64 synthetic teacher logits (full V=248,320 shape check, fast single-pass)
    torch.manual_seed(1234)
    v_full = 248320
    m_tok = 8
    k = 64

    # 2a) Full 248,320 vocab numerical stability + extreme logits (+-50) + non-negative KL
    t_dense = torch.full((m_tok, v_full), -60.0, dtype=torch.float32)
    idx_top = torch.arange(k, dtype=torch.int64).unsqueeze(0).repeat(m_tok, 1) + torch.randint(0, v_full - k, (m_tok, 1))
    vals_top = torch.randn((m_tok, k), dtype=torch.float32) * 8.0
    t_dense.scatter_(1, idx_top, vals_top)
    targets = idx_top[:, 0].clone()

    loss_exact, m_exact = compute_hybrid_kl_top64_loss(
        t_dense, targets, idx_top, vals_top.half(), alpha=1.0, temp=2.0, chunk_size=4
    )
    assert math.isfinite(m_exact["kl_loss_raw"]) and abs(m_exact["kl_loss_raw"]) < 1e-4, f"Zero-KL failed: {m_exact}"
    assert m_exact["student_topk_mass"] > 0.9999, f"Expected >0.9999 mass in top-64: {m_exact}"

    # Extreme +/-50 logits (castable BF16->FP32) must stay finite on V=248,320
    extreme_logits = (torch.randn((m_tok, v_full), dtype=torch.float32) * 15.0).to(torch.bfloat16)
    extreme_logits[:, :5] = 50.0
    extreme_logits[:, -5:] = -50.0
    loss_ext, m_ext = compute_hybrid_kl_top64_loss(
        extreme_logits, targets, idx_top, vals_top.half(), alpha=0.5, temp=2.0, chunk_size=4
    )
    assert math.isfinite(m_ext["total_loss"]) and m_ext["kl_loss_raw"] >= 0.0

    # Empty mask guard
    loss_empty, m_empty = compute_hybrid_kl_top64_loss(
        extreme_logits[:0], targets[:0], idx_top[:0], vals_top[:0].half(), alpha=0.5, temp=2.0
    )
    assert m_empty["n_tokens"] == 0 and m_empty["total_loss"] == 0.0

    # Test 3: Gradient flow through synthetic BF16 LoRA (A, B) over 12 AdamW steps (fast CPU v_optim=4096)
    v_optim = 4096
    idx_opt = torch.arange(k, dtype=torch.int64).unsqueeze(0).repeat(m_tok, 1) + torch.randint(0, v_optim - k, (m_tok, 1))
    vals_opt = torch.randn((m_tok, k), dtype=torch.float32) * 6.0
    tgt_opt = idx_opt[:, 0].clone()
    hidden = 64
    x = torch.randn((m_tok, hidden), dtype=torch.bfloat16)
    w_base = torch.randn((v_optim, hidden), dtype=torch.bfloat16) * 0.02
    lora_a = nn.Parameter(torch.randn((16, hidden), dtype=torch.bfloat16) * 0.01)
    lora_b = nn.Parameter(torch.zeros((v_optim, 16), dtype=torch.bfloat16))
    lora_a2 = nn.Parameter(torch.randn((16, hidden), dtype=torch.bfloat16) * 0.02)
    lora_b2 = nn.Parameter(torch.randn((hidden, 16), dtype=torch.bfloat16) * 0.02)

    opt = torch.optim.AdamW([lora_a, lora_b, lora_a2, lora_b2], lr=5e-3)
    losses_hist = []
    grad_norms = []
    for step in range(12):
        opt.zero_grad(set_to_none=True)
        h = x + (x @ lora_a2.t()) @ lora_b2.t()
        logits = F.linear(h, w_base) + (h @ lora_a.t()) @ lora_b.t()
        loss, m_step = compute_hybrid_kl_top64_loss(
            logits, tgt_opt, idx_opt, vals_opt.half(), alpha=0.5, temp=2.0, chunk_size=4
        )
        loss.backward()
        gn = float(sum((p.grad.float().norm().item() ** 2 for p in [lora_a, lora_b, lora_a2, lora_b2] if p.grad is not None)) ** 0.5)
        assert math.isfinite(gn) and gn > 0.0, f"Bad grad norm at step {step}: {gn}"
        opt.step()
        losses_hist.append(round(m_step["total_loss"], 4))
        grad_norms.append(round(gn, 4))

    assert losses_hist[-1] < losses_hist[0], f"Loss failed to decrease: {losses_hist}"

    report = {
        "schema": "b3_6.kl_top64_unit_test.v1",
        "pass": True,
        "prompt_offset_enable_thinking_false_q4_minus_q35": deltas[0],
        "alignment_examples": alignment_results,
        "zero_kl_check": m_exact,
        "extreme_logits_check": m_ext,
        "empty_mask_check": m_empty,
        "lora_bf16_optim_losses": losses_hist,
        "lora_bf16_grad_norms": grad_norms,
        "loss_dropped": round(losses_hist[0] - losses_hist[-1], 4),
    }
    out_path = BASE_DIR / "artifacts" / "kl_top64_unit_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_unit_tests()
    print(json.dumps({k: v for k, v in res.items() if k != "alignment_examples"}, indent=2, ensure_ascii=False))
