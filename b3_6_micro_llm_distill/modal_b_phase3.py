"""Isolated Modal app for Option B Phase 3 (Blocks 1-4: Aligned KL A/B, 6-Domain Scale, Multi-LoRA B1-gated-v2).

Strict isolation rules:
- App name: b3-6-micro-llm-phase3 (ephemeral modal run only; zero live endpoints on exit).
- Volume mount: qwen4-ladder -> /vol; READ-ONLY teacher /vol/hf/hub/models--Qwen--Qwen4-35B-A3B;
  WRITES ONLY under /vol/b3_6/*.
- Zero writes outside AI-infra-study/b3_6_micro_llm_distill/.
"""

from __future__ import annotations

import ast
import collections
import gzip
import hashlib
import inspect
import json
import math
import os
import pickle
import random
import re
import time
import unicodedata
from array import array
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

APP_NAME = "b3-6-micro-llm-phase3"
VOLUME_NAME = "qwen4-ladder"
MNT = "/vol"
B36_DIR = "/vol/b3_6"
HF_HOME_B36 = "/vol/b3_6/hf"
VLLM_CACHE_B36 = "/vol/b3_6/vllm_cache"
STUDENT_LOCAL_DIR = "/vol/b3_6/models/Qwen3.5-4B"
TEACHER_SNAP_READONLY = (
    "/vol/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/"
    "c93e56b88723044caa5fb44d752795e41f7a0cc8"
)
DATA_DIR_B36 = "/vol/b3_6/data"
LOGITS_DIR_B36 = "/vol/b3_6/logits_top64"
LORAS_DIR_B36 = "/vol/b3_6/loras"
OUT_DIR_B36 = "/vol/b3_6/out"
STUDENT_MODEL_ID = "Qwen/Qwen3.5-4B"

VLLM_IMAGE_TAG = (
    "vllm/vllm-openai@sha256:"
    "5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae"
)

RATE_USD_H = {
    "L4": 0.74,
    "L40S": 1.99,
    "H200": 4.99,
}

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
LADDER_DATA_DIR = REPO_DIR / "b3_5_qwen4_ladder" / "data"
PACK_LOCAL = LADDER_DATA_DIR / "gen_pack.jsonl"
HEADER_LOCAL = LADDER_DATA_DIR / "gen_pack_header.json"
KL_LIB_LOCAL = SCRIPT_DIR / "scripts" / "test_kl_top64_loss.py"
ARTIFACTS_LOCAL = SCRIPT_DIR / "artifacts"
LEDGER_LOCAL = SCRIPT_DIR / "ledger_b.jsonl"

SYS_FIN = (
    "You are a precise bilingual financial analyst. Write 2 to 4 concise step-by-step calculation "
    "or reasoning lines (total response under 150 words). For numeric or multiple-choice questions, "
    "ALWAYS finish with ONLY the final number or single option letter alone on the very last line."
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

_base_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .dockerfile_commands(
        [
            'RUN ln -sf "$(command -v python3)" /usr/local/bin/python && python --version'
        ]
    )
    .env(
        {
            "HF_HOME": HF_HOME_B36,
            "VLLM_CACHE_ROOT": VLLM_CACHE_B36,
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
)

vllm_image = (
    _base_image
    .add_local_file(str(PACK_LOCAL), remote_path="/bundle/data/gen_pack.jsonl")
    .add_local_file(str(HEADER_LOCAL), remote_path="/bundle/data/gen_pack_header.json")
    .add_local_file(str(KL_LIB_LOCAL), remote_path="/bundle/kl_loss_lib.py")
)

train_image = (
    _base_image
    .run_commands(
        [
            "pip install --no-cache-dir --no-deps einops fla-core==0.6.1 flash-linear-attention==0.6.1 "
            "&& python -c \"import fla, einops, transformers, torch; print('train_image OK:', fla.__version__, transformers.__version__, torch.__version__)\""
        ]
    )
    .add_local_file(str(PACK_LOCAL), remote_path="/bundle/data/gen_pack.jsonl")
    .add_local_file(str(HEADER_LOCAL), remote_path="/bundle/data/gen_pack_header.json")
    .add_local_file(str(KL_LIB_LOCAL), remote_path="/bundle/kl_loss_lib.py")
)


def _strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _build_aligned_with_teacher_sys(
    tok_q4,
    tok_q35,
    user_msgs: list[dict[str, str]],
    answer: str,
    teacher_sys_prompt: str | None,
) -> dict[str, Any]:
    """Build exact assistant-aligned sequences: teacher optionally sees system prompt used during generation,
    while student sees only unmodified user messages (matching gen_pack inference contract).
    """
    ans_clean = answer.strip()
    if "<think>" in ans_clean or "</think>" in ans_clean:
        raise ValueError("Assistant answer in non-thinking mode must not contain inline <think> tags.")

    u_only = [m for m in user_msgs if m["role"] != "assistant"]
    if teacher_sys_prompt:
        if u_only and u_only[0].get("role") == "system":
            t_msgs = u_only
        else:
            t_msgs = [{"role": "system", "content": teacher_sys_prompt}] + u_only
    else:
        t_msgs = u_only

    q4_prompt = tok_q4.apply_chat_template(
        t_msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False
    )
    if isinstance(q4_prompt, dict):
        q4_prompt = q4_prompt["input_ids"]

    q35_prompt = tok_q35.apply_chat_template(
        u_only, add_generation_prompt=True, tokenize=True, enable_thinking=False
    )
    if hasattr(q35_prompt, "get"):
        q35_prompt = q35_prompt["input_ids"]

    target_q4 = tok_q4.tokenize_segment(ans_clean, allow_special=False) + [248046]
    target_q35 = tok_q35.encode(ans_clean, add_special_tokens=False) + [248046]
    if target_q4 != target_q35:
        raise AssertionError(
            f"Token mismatch between Qwen4 and Qwen3.5: len {len(target_q4)} vs {len(target_q35)}"
        )

    return {
        "teacher_input_ids": list(q4_prompt) + target_q4,
        "student_input_ids": list(q35_prompt) + target_q35,
        "target_ids": target_q35,
        "prompt_len_q4": len(q4_prompt),
        "prompt_len_q35": len(q35_prompt),
        "assistant_len": len(target_q35),
    }


# ---------------------------------------------------------------------------
# BLOCK 1A: Aligned Top-64 Teacher Extraction (with SYS_FIN) on 1x H200
# ---------------------------------------------------------------------------
@app.function(
    image=vllm_image,
    volumes={MNT: vol},
    gpu="H200",
    memory=65536,
    timeout=600,
    retries=0,
    max_containers=1,
)
def b1_extract_aligned_fin_kl() -> tuple[dict[str, Any], dict[str, Any]]:
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    t_total = time.perf_counter()
    vol.reload()
    Path(LOGITS_DIR_B36).mkdir(parents=True, exist_ok=True)
    Path(OUT_DIR_B36).mkdir(parents=True, exist_ok=True)

    train_path = Path(DATA_DIR_B36) / "train_finanzas.jsonl"
    if not train_path.is_file():
        raise FileNotFoundError(f"Missing Phase 2 cached corpus: {train_path}")

    rows = [json.loads(ln) for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(rows) != 2181:
        print(f"[b1_extract] warning: expected 2181 rows, got {len(rows)}", flush=True)

    tok_q4 = AutoTokenizer.from_pretrained(TEACHER_SNAP_READONLY, trust_remote_code=True)
    tok_q35 = AutoTokenizer.from_pretrained(STUDENT_LOCAL_DIR, trust_remote_code=False)

    llm_kwargs: dict[str, Any] = dict(
        model=TEACHER_SNAP_READONLY,
        tokenizer=TEACHER_SNAP_READONLY,
        trust_remote_code=True,
        quantization="fp8",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        max_logprobs=64,
    )
    sig_init = inspect.signature(LLM.__init__)
    if "limit_mm_per_prompt" in sig_init.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_init.parameters.values()
    ):
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}

    t_load = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_s = round(time.perf_counter() - t_load, 3)

    # 1) Exact prompt_logprobs[k] indexing assertion (ZERO +/-1 shift)
    sanity_str = "The capital of France is Paris."
    sanity_ids = tok_q4.encode(sanity_str, add_special_tokens=False)
    paris_id = tok_q4.encode(" Paris", add_special_tokens=False)[0]
    paris_pos = sanity_ids.index(paris_id)
    sanity_out = llm.generate(
        [TokensPrompt(prompt_token_ids=sanity_ids)],
        sampling_params=SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=64),
        use_tqdm=False,
    )[0]
    plp_paris = sanity_out.prompt_logprobs[paris_pos]
    top1_paris = max(plp_paris.items(), key=lambda kv: float(getattr(kv[1], "logprob", kv[1])))[0]
    if int(top1_paris) != int(paris_id):
        raise RuntimeError(f"Shift bug: expected {paris_id} at {paris_pos}, got {top1_paris}")

    # 2) Mandatory 10-example alignment check: compare t=0 and sequence NLL WITH SYS_FIN vs WITHOUT SYS_FIN
    by_style: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_style[r.get("task_style", "other")].append(r)

    probe10: list[dict[str, Any]] = []
    final_num_rows = [
        r for r in by_style.get("fin_table_numeric", [])
        if "final number only" in r["messages"][0]["content"].lower()
    ]
    probe10.extend((final_num_rows or by_style.get("fin_table_numeric", []))[:3])
    probe10.extend(by_style.get("fin_mc", [])[:3])
    probe10.extend(by_style.get("gsm8k_fin_numeric", [])[:2])
    probe10.extend((by_style.get("own_fact_sft", []) + by_style.get("own_synth_qa_35b", []))[:2])
    probe10 = probe10[:10]

    sp_plp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=64)
    p_sys_list, p_nosys_list = [], []
    al_sys_list, al_nosys_list = [], []
    for r in probe10:
        ans = [m["content"] for m in r["messages"] if m["role"] == "assistant"][-1]
        al_s = _build_aligned_with_teacher_sys(tok_q4, tok_q35, r["messages"], ans, SYS_FIN)
        al_n = _build_aligned_with_teacher_sys(tok_q4, tok_q35, r["messages"], ans, None)
        al_sys_list.append(al_s)
        al_nosys_list.append(al_n)
        p_sys_list.append(TokensPrompt(prompt_token_ids=al_s["teacher_input_ids"]))
        p_nosys_list.append(TokensPrompt(prompt_token_ids=al_n["teacher_input_ids"]))

    outs_sys = llm.generate(p_sys_list, sampling_params=sp_plp, use_tqdm=False)
    outs_nosys = llm.generate(p_nosys_list, sampling_params=sp_plp, use_tqdm=False)

    def _inspect_plp_seq(al: dict[str, Any], plps_all) -> dict[str, Any]:
        p4_len = al["prompt_len_q4"]
        m_len = al["assistant_len"]
        plps = plps_all[p4_len : p4_len + m_len]
        tgt = al["target_ids"]
        step0 = plps[0]
        sorted0 = sorted(
            ((float(getattr(v, "logprob", v)), int(k)) for k, v in step0.items()),
            reverse=True,
        )
        top5_0 = [
            {
                "id": tid,
                "tok": tok_q4.decode([tid]),
                "prob": round(math.exp(lp), 4),
                "lp": round(lp, 4),
            }
            for lp, tid in sorted0[:5]
        ]
        # Target logprob at t=0 and mean across assistant tokens (if within top-64 else floor)
        nlls = []
        hits_top64 = 0
        for step_d, tid in zip(plps, tgt):
            if tid in step_d:
                lp = float(getattr(step_d[tid], "logprob", step_d[tid]))
                nlls.append(-lp)
                hits_top64 += 1
            else:
                min_lp = min(float(getattr(v, "logprob", v)) for v in step_d.values())
                nlls.append(-(min_lp - 1.0))
        t0_hit = tgt[0] in step0
        t0_prob = round(math.exp(float(getattr(step0[tgt[0]], "logprob", step0[tgt[0]]))), 4) if t0_hit else 0.0
        return {
            "t0_target_id": int(tgt[0]),
            "t0_target_tok": tok_q4.decode([tgt[0]]),
            "t0_target_in_top64": bool(t0_hit),
            "t0_target_prob": t0_prob,
            "t0_top5": top5_0,
            "mean_nll": round(sum(nlls) / max(len(nlls), 1), 4),
            "top64_recall": round(hits_top64 / max(len(tgt), 1), 4),
        }

    sanity_items = []
    for r, al_s, o_s, al_n, o_n in zip(probe10, al_sys_list, outs_sys, al_nosys_list, outs_nosys):
        inf_s = _inspect_plp_seq(al_s, o_s.prompt_logprobs)
        inf_n = _inspect_plp_seq(al_n, o_n.prompt_logprobs)
        sanity_items.append(
            {
                "id": r["id"],
                "task_style": r.get("task_style"),
                "needs_teacher_gen": bool(r.get("needs_teacher_gen", True)),
                "with_sys_fin": inf_s,
                "without_sys_fin": inf_n,
                "t0_prob_gain": round(inf_s["t0_target_prob"] - inf_n["t0_target_prob"], 4),
                "mean_nll_reduction": round(inf_n["mean_nll"] - inf_s["mean_nll"], 4),
            }
        )

    avg_nll_sys = sum(x["with_sys_fin"]["mean_nll"] for x in sanity_items) / len(sanity_items)
    avg_nll_nosys = sum(x["without_sys_fin"]["mean_nll"] for x in sanity_items) / len(sanity_items)
    avg_rec_sys = sum(x["with_sys_fin"]["top64_recall"] for x in sanity_items) / len(sanity_items)
    avg_rec_nosys = sum(x["without_sys_fin"]["top64_recall"] for x in sanity_items) / len(sanity_items)
    gen_subset = [x for x in sanity_items if x["needs_teacher_gen"]]
    gen_t0_sys = sum(x["with_sys_fin"]["t0_target_prob"] for x in gen_subset) / max(len(gen_subset), 1)
    gen_t0_nosys = sum(x["without_sys_fin"]["t0_target_prob"] for x in gen_subset) / max(len(gen_subset), 1)

    sanity_report = {
        "schema": "b3_6.kl_aligned_sanity.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "paris_shift_check": {
            "pass": True,
            "paris_id": int(paris_id),
            "top1_at_paris_pos": int(top1_paris),
        },
        "summary_10_examples": {
            "n_examples": len(sanity_items),
            "avg_seq_nll_with_sys_fin": round(avg_nll_sys, 4),
            "avg_seq_nll_without_sys_fin": round(avg_nll_nosys, 4),
            "nll_improved_by_sys_fin": round(avg_nll_nosys - avg_nll_sys, 4),
            "avg_top64_recall_with_sys_fin": round(avg_rec_sys, 4),
            "avg_top64_recall_without_sys_fin": round(avg_rec_nosys, 4),
            "gen_subset_avg_t0_target_prob_with_sys_fin": round(gen_t0_sys, 4),
            "gen_subset_avg_t0_target_prob_without_sys_fin": round(gen_t0_nosys, 4),
            "alignment_assertion_pass": bool(avg_nll_sys < avg_nll_nosys and gen_t0_sys > gen_t0_nosys),
        },
        "examples": sanity_items,
    }
    print(f"[b1_extract] sanity summary: {json.dumps(sanity_report['summary_10_examples'])}", flush=True)
    if not sanity_report["summary_10_examples"]["alignment_assertion_pass"]:
        raise RuntimeError(f"Sanity assertion failed: {sanity_report['summary_10_examples']}")

    # 3) Full extraction over all 2,181 FINANZAS examples
    # Check whether `already` (needs_teacher_gen=False) had better NLL with or without SYS_FIN in probe10
    own_sub = [x for x in sanity_items if not x["needs_teacher_gen"]]
    own_nll_sys = sum(x["with_sys_fin"]["mean_nll"] for x in own_sub) / max(len(own_sub), 1)
    own_nll_nosys = sum(x["without_sys_fin"]["mean_nll"] for x in own_sub) / max(len(own_sub), 1)
    use_sys_on_own = (own_nll_sys <= own_nll_nosys)
    sanity_report["summary_10_examples"]["own_subset_nll_sys"] = round(own_nll_sys, 4)
    sanity_report["summary_10_examples"]["own_subset_nll_nosys"] = round(own_nll_nosys, 4)
    sanity_report["summary_10_examples"]["use_sys_on_own"] = use_sys_on_own
    print(
        f"[b1_extract] own_subset nll_sys={own_nll_sys:.4f} vs nosys={own_nll_nosys:.4f} -> use_sys_on_own={use_sys_on_own}",
        flush=True,
    )

    t_ext0 = time.perf_counter()
    aligned_rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for r in rows:
        ans = [m["content"] for m in r["messages"] if m["role"] == "assistant"][-1]
        is_gen = bool(r.get("needs_teacher_gen", True))
        tsys = SYS_FIN if (is_gen or use_sys_on_own) else None
        al = _build_aligned_with_teacher_sys(tok_q4, tok_q35, r["messages"], ans, tsys)
        aligned_rows.append((r, al))

    all_idx_chunks = []
    all_val_chunks = []
    meta_examples = []
    tok_offset = 0
    matched_target0_top64 = 0

    for start in range(0, len(aligned_rows), 64):
        batch = aligned_rows[start : start + 64]
        prompts = [TokensPrompt(prompt_token_ids=al["teacher_input_ids"]) for _, al in batch]
        outs = llm.generate(prompts, sampling_params=sp_plp, use_tqdm=False)

        b_idx, b_val = [], []
        for (r, al), o in zip(batch, outs):
            p4_len = al["prompt_len_q4"]
            m_len = al["assistant_len"]
            plps = o.prompt_logprobs[p4_len : p4_len + m_len]
            if len(plps) != m_len:
                raise RuntimeError(f"Expected {m_len} plps, got {len(plps)} for {r['id']}")
            if al["target_ids"][0] in plps[0]:
                matched_target0_top64 += 1

            ex_idx, ex_val = [], []
            for step_d in plps:
                items = sorted(
                    ((float(getattr(v, "logprob", v)), int(k)) for k, v in step_d.items()),
                    reverse=True,
                )[:64]
                while len(items) < 64:
                    items.append((-100.0, 0))
                ex_val.append([x[0] for x in items])
                ex_idx.append([x[1] for x in items])

            b_idx.append(torch.tensor(ex_idx, dtype=torch.int32))
            b_val.append(torch.tensor(ex_val, dtype=torch.float16))
            meta_examples.append(
                {
                    "id": r["id"],
                    "source": r["source"],
                    "lang": r["lang"],
                    "task_style": r["task_style"],
                    "student_input_ids": torch.tensor(al["student_input_ids"], dtype=torch.int32),
                    "prompt_len_s": al["prompt_len_q35"],
                    "assistant_len": m_len,
                    "tok_offset": tok_offset,
                }
            )
            tok_offset += m_len

        all_idx_chunks.append(torch.cat(b_idx, dim=0))
        all_val_chunks.append(torch.cat(b_val, dim=0))
        if (start // 64) % 8 == 0 or (start + 64) >= len(aligned_rows):
            print(
                f"[b1_extract] FINANZAS done={min(start + 64, len(aligned_rows))}/{len(aligned_rows)} asst_toks={tok_offset}",
                flush=True,
            )

    topk_indices = torch.cat(all_idx_chunks, dim=0).contiguous()
    topk_values = torch.cat(all_val_chunks, dim=0).contiguous()
    assert topk_indices.shape == (tok_offset, 64)
    assert topk_values.shape == (tok_offset, 64)

    pt_path = Path(LOGITS_DIR_B36) / "finanzas_sys_aligned.pt"
    torch.save(
        {
            "domain": "FINANZAS",
            "sys_aligned": True,
            "use_sys_on_own": use_sys_on_own,
            "topk": 64,
            "n_examples": len(meta_examples),
            "n_assistant_tokens": tok_offset,
            "examples": meta_examples,
            "topk_indices": topk_indices,
            "topk_values": topk_values,
        },
        pt_path,
    )

    extract_s = round(time.perf_counter() - t_ext0, 3)
    wall_s = round(time.perf_counter() - t_total, 3)
    est_usd = round((wall_s / 3600.0) * RATE_USD_H["H200"], 4)

    extract_meta = {
        "schema": "b3_6.b1_kl_aligned_extract.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": "H200",
        "rate_usd_h": RATE_USD_H["H200"],
        "n_examples": len(meta_examples),
        "n_assistant_tokens": int(tok_offset),
        "t0_top64_hit_rate": round(matched_target0_top64 / max(len(meta_examples), 1), 4),
        "pt_path": str(pt_path),
        "pt_size_mb": round(pt_path.stat().st_size / (1024 * 1024), 2),
        "load_s": load_s,
        "extract_s": extract_s,
        "container_wall_s": wall_s,
        "est_usd": est_usd,
    }
    (Path(OUT_DIR_B36) / "kl_aligned_sanity.json").write_text(
        json.dumps(sanity_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (Path(OUT_DIR_B36) / "kl_aligned_extract_meta.json").write_text(
        json.dumps(extract_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    vol.commit()
    return sanity_report, extract_meta


# ---------------------------------------------------------------------------
# BLOCK 1B: Train lora_finanzas_kl_aligned (1x L40S, identical order/steps)
# ---------------------------------------------------------------------------
@app.function(
    image=train_image,
    volumes={MNT: vol},
    gpu="L40S",
    timeout=900,
    retries=0,
    max_containers=1,
)
def b1_train_fin_kl_aligned(
    epochs: int = 2,
    micro_batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 2e-4,
    alpha_kl: float = 0.25,
    temp_kl: float = 1.0,
) -> dict[str, Any]:
    """Identical data order, LR, seed, 248 modules (r=32, alpha=64) to lora_finanzas_sft,
    with calibrated KL magnitude: temp_kl=1.0, alpha_kl=0.25 (0.25*KL_Top64 + 0.75*CE -> zero T^2 blowup).
    """
    import sys

    sys.path.insert(0, "/bundle")
    import kl_loss_lib as KL

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from transformers import Qwen3_5ForConditionalGeneration

    t_total = time.perf_counter()
    vol.reload()
    Path(LORAS_DIR_B36).mkdir(parents=True, exist_ok=True)
    Path(OUT_DIR_B36).mkdir(parents=True, exist_ok=True)

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int = 32, lora_alpha: int = 64):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.r = r
            self.lora_alpha = lora_alpha
            self.scaling = float(lora_alpha) / float(r)
            in_f = base.in_features
            out_f = base.out_features
            dev = base.weight.device
            dt = base.weight.dtype
            self.lora_A = nn.Parameter(torch.empty((r, in_f), device=dev, dtype=dt))
            self.lora_B = nn.Parameter(torch.zeros((out_f, r), device=dev, dtype=dt))
            self.reset_lora(seed=1234)

        def reset_lora(self, seed: int = 1234) -> None:
            g = torch.Generator(device=self.lora_A.device).manual_seed(seed)
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5), generator=g)
                self.lora_B.zero_()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling

    t_load = time.perf_counter()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        STUDENT_LOCAL_DIR, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)

    target_pat = re.compile(
        r"^model\.language_model\.layers\.\d+\."
        r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
        r"|linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
        r"|mlp\.(?:gate_proj|up_proj|down_proj))$"
    )
    wrapped: dict[str, LoRALinear] = {}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and target_pat.match(name):
            parent_p, _, child = name.rpartition(".")
            lmod = LoRALinear(mod, r=32, lora_alpha=64)
            setattr(model.get_submodule(parent_p), child, lmod)
            wrapped[name] = lmod
    assert len(wrapped) == 248, f"Expected 248 modules, got {len(wrapped)}"

    for idx_m, (_, lm) in enumerate(sorted(wrapped.items())):
        lm.reset_lora(seed=1234 + idx_m)

    emb = model.get_input_embeddings()
    if emb is not None:
        emb.register_forward_hook(lambda _m, _inp, out: out.requires_grad_(True) if isinstance(out, torch.Tensor) else out)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    backbone = model.model
    lm_head = model.lm_head
    load_s = round(time.perf_counter() - t_load, 3)

    pt_data = torch.load(Path(LOGITS_DIR_B36) / "finanzas_sys_aligned.pt", map_location="cpu", weights_only=False)
    exs = pt_data["examples"]
    all_topk_idx = pt_data["topk_indices"]
    all_topk_val = pt_data["topk_values"]

    rng = random.Random(1234)
    n_ex = len(exs)
    batches_all: list[list[int]] = []
    for _ep in range(epochs):
        order = list(range(n_ex))
        rng.shuffle(order)
        ep_batches = []
        for b_start in range(0, n_ex, 64):
            chunk = sorted(order[b_start : b_start + 64], key=lambda idx: len(exs[idx]["student_input_ids"]))
            for m_start in range(0, len(chunk), micro_batch_size):
                ep_batches.append(chunk[m_start : m_start + micro_batch_size])
        rng.shuffle(ep_batches)
        batches_all.extend(ep_batches)

    total_opt_steps = max(1, len(batches_all) // grad_accum)
    warmup_steps = max(5, int(round(0.06 * total_opt_steps)))
    min_lr_ratio = 0.05

    lora_params = [p for lm in wrapped.values() for p in (lm.lora_A, lm.lora_B)]
    optimizer = torch.optim.AdamW(lora_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    def get_lr(step_i: int) -> float:
        if step_i < warmup_steps:
            return lr * float(step_i + 1) / float(warmup_steps)
        prog = float(step_i - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_f)

    torch.cuda.reset_peak_memory_stats()
    t_run = time.perf_counter()
    curve = []
    optimizer.zero_grad(set_to_none=True)

    tot_tokens_seen = 0
    acc_ce, acc_kl, acc_tot, acc_n = 0.0, 0.0, 0.0, 0
    opt_step = 0

    for mb_i, mb_indices in enumerate(batches_all):
        bsz = len(mb_indices)
        max_len = max(len(exs[idx]["student_input_ids"]) for idx in mb_indices)
        input_ids = torch.full((bsz, max_len), 248044, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        batch_tk_idx, batch_tk_val = [], []

        for r_i, ex_idx in enumerate(mb_indices):
            ex = exs[ex_idx]
            s_ids = ex["student_input_ids"].long()
            ls = s_ids.numel()
            p_len = ex["prompt_len_s"]
            m_len = ex["assistant_len"]
            t_off = ex["tok_offset"]
            input_ids[r_i, :ls] = s_ids
            attn_mask[r_i, :ls] = 1
            labels[r_i, p_len : p_len + m_len] = s_ids[p_len : p_len + m_len]
            tot_tokens_seen += m_len
            batch_tk_idx.append(all_topk_idx[t_off : t_off + m_len])
            batch_tk_val.append(all_topk_val[t_off : t_off + m_len])

        input_ids = input_ids.to("cuda:0", non_blocking=True)
        attn_mask = attn_mask.to("cuda:0", non_blocking=True)
        labels = labels.to("cuda:0", non_blocking=True)

        shift_labels = labels[:, 1:]
        active_mask = shift_labels.ne(-100)
        active_targets = shift_labels[active_mask]

        bb_out = backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        active_hidden = bb_out.last_hidden_state[:, :-1, :][active_mask]
        active_logits = lm_head(active_hidden)

        tk_idx = torch.cat(batch_tk_idx, dim=0).to("cuda:0", non_blocking=True)
        tk_val = torch.cat(batch_tk_val, dim=0).to("cuda:0", non_blocking=True)
        assert tk_idx.shape[0] == active_targets.shape[0]

        loss, metrics = KL.compute_hybrid_kl_top64_loss(
            active_logits,
            active_targets,
            topk_indices=tk_idx,
            topk_values=tk_val,
            alpha=alpha_kl,
            temp=temp_kl,
            chunk_size=512,
        )
        (loss / float(grad_accum)).backward()

        acc_ce += metrics["ce_loss"]
        acc_kl += metrics["kl_loss_raw"]
        acc_tot += metrics["total_loss"]
        acc_n += 1

        is_step = ((mb_i + 1) % grad_accum == 0) or ((mb_i + 1) == len(batches_all))
        if is_step:
            cur_lr = get_lr(opt_step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad_norm={grad_norm} at step {opt_step}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            if opt_step == 1 or opt_step % 25 == 0 or (mb_i + 1) == len(batches_all):
                pt = {
                    "step": opt_step,
                    "lr": round(cur_lr, 7),
                    "ce_loss": round(acc_ce / max(acc_n, 1), 4),
                    "kl_loss_raw": round(acc_kl / max(acc_n, 1), 4),
                    "total_loss": round(acc_tot / max(acc_n, 1), 4),
                    "grad_norm": round(grad_norm, 4),
                    "s_topk_mass": round(metrics["student_topk_mass"], 4),
                }
                curve.append(pt)
                print(f"[b1_kl_aligned] {pt}", flush=True)
            acc_ce, acc_kl, acc_tot, acc_n = 0.0, 0.0, 0.0, 0

    train_s = round(time.perf_counter() - t_run, 3)
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    out_dir = Path(LORAS_DIR_B36) / "lora_finanzas_kl_aligned"
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for path, lm in wrapped.items():
        prefix = f"base_model.model.{path}"
        tensors[f"{prefix}.lora_A.weight"] = lm.lora_A.detach().to("cpu", dtype=torch.bfloat16).contiguous()
        tensors[f"{prefix}.lora_B.weight"] = lm.lora_B.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": sorted({k.rsplit(".", 1)[-1] for k in wrapped.keys()}),
        "base_model_name_or_path": STUDENT_LOCAL_DIR,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    wall_s = round(time.perf_counter() - t_total, 3)
    est_usd = round((wall_s / 3600.0) * RATE_USD_H["L40S"], 4)
    meta = {
        "schema": "b3_6.b1_kl_aligned_train.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": "lora_finanzas_kl_aligned",
        "gpu": "L40S",
        "rate_usd_h": RATE_USD_H["L40S"],
        "alpha_kl": alpha_kl,
        "temp_kl": temp_kl,
        "epochs": epochs,
        "opt_steps": opt_step,
        "examples": n_ex,
        "assistant_tokens_seen": int(tot_tokens_seen),
        "load_s": load_s,
        "train_s": train_s,
        "asst_tok_per_s": round(tot_tokens_seen / max(train_s, 1e-6), 1),
        "peak_vram_gib": peak_vram_gib,
        "size_mib": round((out_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2),
        "container_wall_s": wall_s,
        "est_usd": est_usd,
        "curve": curve,
    }
    (Path(OUT_DIR_B36) / "kl_aligned_train_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    vol.commit()
    return meta


# ---------------------------------------------------------------------------
# BLOCK 1C: Evaluate lora_finanzas_kl_aligned on exact 912 items (1x L4)
# ---------------------------------------------------------------------------
@app.function(
    image=vllm_image,
    volumes={MNT: vol},
    gpu="L4",
    timeout=900,
    retries=0,
    max_containers=1,
)
def b1_eval_fin_kl_aligned(batch_size: int = 256) -> tuple[dict[str, Any], bytes]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t_total = time.perf_counter()
    vol.reload()

    header = json.loads(Path("/bundle/data/gen_pack_header.json").read_text(encoding="utf-8"))
    pack = [
        json.loads(line)
        for line in Path("/bundle/data/gen_pack.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    fin_items = [it for it in pack if it["suite"] in ("finqa", "mmlu_prox_es", "humaneval", "escritura")]
    sampling_cfgs = header["sampling"]
    sampling_by_kind = header["sampling_by_kind"]

    lora_path = str(Path(LORAS_DIR_B36) / "lora_finanzas_kl_aligned")
    tok = AutoTokenizer.from_pretrained(STUDENT_LOCAL_DIR, trust_remote_code=False)

    llm_kwargs: dict[str, Any] = dict(
        model=STUDENT_LOCAL_DIR,
        tokenizer=STUDENT_LOCAL_DIR,
        trust_remote_code=True,
        quantization="fp8",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enable_lora=True,
        max_loras=2,
        max_lora_rank=32,
    )
    sig_init = inspect.signature(LLM.__init__)
    if "limit_mm_per_prompt" in sig_init.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_init.parameters.values()
    ):
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}

    t_load = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_s = round(time.perf_counter() - t_load, 3)

    req = LoRARequest("lora_finanzas_kl_aligned", 1, lora_path)

    by_prof: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for it in fin_items:
        by_prof[sampling_by_kind.get(it["kind"], "default")].append(it)

    preds = []
    tot_ctok = 0
    t_gen = time.perf_counter()
    for prof, plist in by_prof.items():
        scfg = sampling_cfgs[prof]
        sp = SamplingParams(
            temperature=float(scfg["temperature"]),
            top_p=float(scfg["top_p"]),
            seed=int(scfg["seed"]),
            max_tokens=int(scfg["max_tokens"]),
        )
        for start in range(0, len(plist), batch_size):
            batch = plist[start : start + batch_size]
            prompts_str = [
                tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                for it in batch
            ]
            outs = llm.generate(prompts_str, sampling_params=sp, lora_request=[req] * len(batch), use_tqdm=False)
            for it, o in zip(batch, outs):
                cand = o.outputs[0]
                ctok = len(cand.token_ids or [])
                tot_ctok += ctok
                preds.append(
                    {
                        "id": it["id"],
                        "suite": it["suite"],
                        "kind": it["kind"],
                        "lang": it["lang"],
                        "domain": it["domain"],
                        "rung": "lora_finanzas_kl_aligned",
                        "profile": prof,
                        "text": cand.text,
                        "finish_reason": cand.finish_reason,
                        "prompt_tokens": len(o.prompt_token_ids or []),
                        "completion_tokens": ctok,
                    }
                )
    gen_s = round(time.perf_counter() - t_gen, 3)

    order_idx = {it["id"]: idx for idx, it in enumerate(pack)}
    preds.sort(key=lambda r: order_idx.get(r["id"], 999999))
    raw_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n").encode("utf-8")
    wall_s = round(time.perf_counter() - t_total, 3)

    meta = {
        "schema": "b3_6.b1_kl_aligned_eval.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rung": "lora_finanzas_kl_aligned",
        "gpu": "L4",
        "rate_usd_h": RATE_USD_H["L4"],
        "items": len(preds),
        "completion_tokens": tot_ctok,
        "load_s": load_s,
        "eval_s": gen_s,
        "tok_per_s": round(tot_ctok / max(gen_s, 1e-6), 2),
        "container_wall_s": wall_s,
        "est_usd": round((wall_s / 3600.0) * RATE_USD_H["L4"], 4),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }
    (Path(OUT_DIR_B36) / "kl_aligned_eval_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    vol.commit()
    return meta, gzip.compress(raw_bytes, compresslevel=6)


def _append_ledger(entry: dict[str, Any]) -> None:
    LEDGER_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    cum = 0.0
    if LEDGER_LOCAL.exists():
        for line in LEDGER_LOCAL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    cum += float(json.loads(line).get("est_usd", 0.0))
                except Exception:
                    pass
    entry["cum_usd"] = round(cum + float(entry.get("est_usd", 0.0)), 4)
    with LEDGER_LOCAL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


@app.local_entrypoint()
def main(mode: str = "b1-kl-extract", batch_size: int = 256) -> None:
    ARTIFACTS_LOCAL.mkdir(parents=True, exist_ok=True)

    if mode == "b1-kl-extract":
        sanity, meta = b1_extract_aligned_fin_kl.remote()
        (ARTIFACTS_LOCAL / "kl_aligned_sanity.json").write_text(
            json.dumps(sanity, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (ARTIFACTS_LOCAL / "kl_aligned_extract_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _append_ledger(
            {
                "ts_utc": meta["timestamp_utc"],
                "phase": "phase3_b1_kl_extract",
                "gpu": "H200",
                "rate_usd_h": meta["rate_usd_h"],
                "wall_s": meta["container_wall_s"],
                "est_usd": meta["est_usd"],
                "status": "ok",
                "notes": f"fin_sys_aligned n={meta['n_examples']}({meta['n_assistant_tokens']}tok), t0_hit={meta['t0_top64_hit_rate']}",
            }
        )
        print(json.dumps({"sanity": sanity["summary_10_examples"], "extract": meta}, indent=2, ensure_ascii=False))
        return

    if mode == "b1-kl-train":
        meta = b1_train_fin_kl_aligned.remote()
        (ARTIFACTS_LOCAL / "kl_aligned_train_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _append_ledger(
            {
                "ts_utc": meta["timestamp_utc"],
                "phase": "phase3_b1_kl_train",
                "gpu": "L40S",
                "rate_usd_h": meta["rate_usd_h"],
                "wall_s": meta["container_wall_s"],
                "est_usd": meta["est_usd"],
                "status": "ok",
                "notes": f"fin_kl_aligned alpha={meta['alpha_kl']}, T={meta['temp_kl']}, steps={meta['opt_steps']}",
            }
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    if mode == "b1-kl-eval":
        meta, gz = b1_eval_fin_kl_aligned.remote(batch_size=batch_size)
        raw = gzip.decompress(gz)
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
        (ARTIFACTS_LOCAL / "gen_lora_finanzas_kl_aligned.jsonl").write_bytes(raw)
        (ARTIFACTS_LOCAL / "kl_aligned_eval_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _append_ledger(
            {
                "ts_utc": meta["timestamp_utc"],
                "phase": "phase3_b1_kl_eval",
                "gpu": "L4",
                "rate_usd_h": meta["rate_usd_h"],
                "wall_s": meta["container_wall_s"],
                "est_usd": meta["est_usd"],
                "status": "ok",
                "notes": f"fin_kl_aligned items={meta['items']}, tok={meta['completion_tokens']}",
            }
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    raise ValueError(f"Unknown mode={mode}")
