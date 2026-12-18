"""Isolated Modal app for Option B Phase 2 (2-Domain Pilot: FINANZAS + CODIFICACION).

Strict isolation rules:
- App name: b3-6-micro-llm-distill (independent from Stage 1 probe and Option A apps).
- Volume mount: qwen4-ladder -> /vol; READ-ONLY access to cached teacher /vol/hf/hub/models--Qwen--Qwen4-35B-A3B;
  WRITES ONLY under /vol/b3_6/*.
- Read-only repo bundles: gen_pack.jsonl, gen_pack_header.json, test_kl_top64_loss.py.
- Local outputs saved ONLY inside b3_6_micro_llm_distill/artifacts/ and ledger_b.jsonl.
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

APP_NAME = "b3-6-micro-llm-distill"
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


# ---------------------------------------------------------------------------
# Shared text / scoring / anti-contamination helpers (matching score_gen.py)
# ---------------------------------------------------------------------------
_WS_RE = re.compile(r"\s+")


def _strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _extract_mc_letter(text: str, n_options: int = 10) -> str | None:
    s = _strip_think(text).strip()
    if not s:
        return None
    valid = "ABCDEFGHIJ"[:n_options]
    m = re.match(rf"^\s*\**([{valid}])\**(?:\s*[\)\.\:]|\s*$)", s)
    if m:
        return m.group(1)
    for pat in (
        rf"(?:respuesta|answer|opci[oó]n|correcta?)\s*(?:es|is|:)?\s*\**([{valid}])\b",
        rf"\b([{valid}])\s*\)",
    ):
        ms = re.findall(pat, s, flags=re.I)
        if ms:
            cand = ms[-1].upper()
            if cand in valid:
                return cand
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if lines:
        m_last = re.search(rf"\b([{valid}])\b\.?\s*$", lines[-1])
        if m_last:
            return m_last.group(1)
    return None


def _parse_number(raw: str) -> float | None:
    s = _strip_think(raw).strip()
    if not s:
        return None
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    tail = lines[-1] if lines else s
    for cand_str in (tail, s):
        m_paren = re.findall(r"\(\s*[-+]?[\d,]+(?:\.\d+)?\s*\)", cand_str)
        if m_paren and cand_str == tail:
            val = m_paren[-1].strip("() ").replace(",", "")
            try:
                v = float(val)
                return -abs(v) if v >= 0 else v
            except ValueError:
                pass
        nums = re.findall(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?", cand_str)
        if nums:
            tok = nums[-1].replace(",", "").rstrip("%")
            try:
                return float(tok)
            except ValueError:
                continue
    return None


def _score_numeric(pred_text: str, gold_str: str, rel_tol: float = 0.015) -> bool:
    pred = _parse_number(pred_text)
    if pred is None or not math.isfinite(pred):
        return False
    g_raw = str(gold_str).strip()
    is_g_pct = g_raw.endswith("%")
    g_val = _parse_number(g_raw)
    if g_val is None or not math.isfinite(g_val):
        return False
    cands = [pred]
    if "%" in _strip_think(pred_text) and not is_g_pct and abs(g_val) <= 1.0:
        cands.append(pred / 100.0)
    elif is_g_pct and "%" not in _strip_think(pred_text):
        cands.append(pred * 100.0)
    return any(abs(c - g_val) <= rel_tol * max(abs(g_val), 1e-12) for c in cands)


def _extract_python_code(text: str) -> str:
    s = _strip_think(text)
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", s, flags=re.S | re.I)
    if m:
        return m[-1].strip()
    return s.strip()


def _rep_rate_4gram(text: str) -> float:
    toks = text.lower().split()
    if len(toks) < 8:
        return 0.0
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return 1.0 - (len(set(grams)) / max(len(grams), 1))


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", text)).strip().lower()


def _sha256_norm(text: str) -> str:
    return hashlib.sha256(_norm_text(text).encode("utf-8")).hexdigest()


def _token_windows_from_ids(ids: list[int], n: int = 32) -> set[bytes]:
    if not ids:
        return set()
    raw = array("q", ids).tobytes()
    mv = memoryview(raw)
    step = 8
    if len(ids) < n:
        return {hashlib.blake2b(mv, digest_size=12).digest()}
    span = n * step
    return {
        hashlib.blake2b(mv[i * step : i * step + span], digest_size=12).digest()
        for i in range(len(ids) - n + 1)
    }


def _rewrite_brief_cot_prompt(item: dict[str, Any]) -> list[dict[str, str]]:
    msgs = [dict(m) for m in item["messages"]]
    txt = msgs[-1]["content"]
    suite = item["suite"]
    if suite == "finqa":
        old = "Answer with the final number only (no units, no words)."
        new = (
            "First show your concise calculation in 2-4 brief steps, then write only "
            "the final number on the last line (no units, no words)."
        )
        txt = txt.replace(old, new) if old in txt else f"{txt}\n{new}"
    elif suite == "mmlu_prox_es":
        old = "Responde únicamente con la letra de la opción correcta."
        new = (
            "Muestra tu razonamiento conciso en 2-4 pasos breves y termina con "
            "únicamente la letra de la opción correcta en la última línea."
        )
        txt = txt.replace(old, new) if old in txt else f"{new}\n\n{txt}"
    msgs[-1]["content"] = txt
    return msgs


# ---------------------------------------------------------------------------
# BLOCK 1: Virgin brief-CoT baseline on FinQA (300) + MMLU-ProX ES (400)
# ---------------------------------------------------------------------------
@app.function(
    image=vllm_image,
    volumes={MNT: vol},
    gpu="L4",
    timeout=600,
    retries=0,
    max_containers=1,
)
def b1_brief_cot_eval(batch_size: int = 256) -> tuple[dict[str, Any], bytes]:
    import torch
    import transformers
    import vllm
    from vllm import LLM, SamplingParams

    t_total = time.perf_counter()
    for d in [B36_DIR, HF_HOME_B36, VLLM_CACHE_B36, DATA_DIR_B36, LOGITS_DIR_B36, LORAS_DIR_B36, OUT_DIR_B36]:
        Path(d).mkdir(parents=True, exist_ok=True)

    header = json.loads(Path("/bundle/data/gen_pack_header.json").read_text(encoding="utf-8"))
    target_items = [
        json.loads(line)
        for line in Path("/bundle/data/gen_pack.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("suite") in ("finqa", "mmlu_prox_es")
    ]
    llm_kwargs: dict[str, Any] = dict(
        model=STUDENT_LOCAL_DIR,
        tokenizer=STUDENT_LOCAL_DIR,
        trust_remote_code=True,
        quantization="fp8",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
    )
    sig_init = inspect.signature(LLM.__init__)
    if "limit_mm_per_prompt" in sig_init.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_init.parameters.values()
    ):
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}

    t_load = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_s = round(time.perf_counter() - t_load, 3)

    scfg = header["sampling"]["default"]
    sp = SamplingParams(
        temperature=float(scfg["temperature"]),
        top_p=float(scfg["top_p"]),
        seed=int(scfg["seed"]),
        max_tokens=int(scfg["max_tokens"]),
    )

    pred_rows: list[dict[str, Any]] = []
    tot_ptok, tot_ctok = 0, 0
    t_gen = time.perf_counter()
    for start in range(0, len(target_items), batch_size):
        batch = target_items[start : start + batch_size]
        outs = llm.chat(
            [_rewrite_brief_cot_prompt(it) for it in batch],
            sampling_params=sp,
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        for it, o in zip(batch, outs):
            cand = o.outputs[0]
            ptok = len(o.prompt_token_ids or [])
            ctok = len(cand.token_ids or [])
            tot_ptok += ptok
            tot_ctok += ctok
            pred_rows.append(
                {
                    "id": it["id"],
                    "suite": it["suite"],
                    "kind": it["kind"],
                    "lang": it["lang"],
                    "domain": it["domain"],
                    "rung": "b_virgin_brief_cot",
                    "profile": "default",
                    "text": cand.text,
                    "finish_reason": cand.finish_reason,
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                }
            )
    gen_s = round(time.perf_counter() - t_gen, 3)
    jsonl_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in pred_rows) + "\n").encode("utf-8")
    wall_s = round(time.perf_counter() - t_total, 3)
    meta = {
        "schema": "b3_6.b1_brief_cot_meta.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rung": "b_virgin_brief_cot",
        "gpu": "L4",
        "rate_usd_h": RATE_USD_H["L4"],
        "items": len(pred_rows),
        "pred_sha256": hashlib.sha256(jsonl_bytes).hexdigest(),
        "load_s": load_s,
        "gen_s": gen_s,
        "container_wall_s": wall_s,
        "est_usd": round((wall_s / 3600.0) * RATE_USD_H["L4"], 4),
        "prompt_tokens_total": tot_ptok,
        "completion_tokens_total": tot_ctok,
    }
    return meta, gzip.compress(jsonl_bytes, compresslevel=6)


# ---------------------------------------------------------------------------
# BLOCK 2: Consolidated Qwen4-35B on 1x H200 -> Teacher Traces + Top-64 Cache
# ---------------------------------------------------------------------------
@app.function(
    image=vllm_image,
    volumes={MNT: vol},
    gpu="H200",
    memory=65536,
    timeout=1140,
    retries=0,
    max_containers=1,
)
def b2_teacher_cache(max_keep_per_domain: int = 2250, max_seq_len: int = 1536) -> dict[str, Any]:
    """Single H200 run (cap $1.60):
    1) Generate concise step-by-step teacher responses (`enable_thinking=False`) for FINANZAS & CODIFICACION,
       verify exact_gold (numeric/mc) and ast.parse (python_ast), and re-audit 32-tok anti-contamination.
    2) Extract exact aligned Top-64 teacher logprobs via vLLM prompt_logprobs=64 in the SAME engine load.
    """
    import sys
    sys.path.insert(0, "/bundle")
    import kl_loss_lib as KL

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    t_total = time.perf_counter()
    vol.reload()
    for d in [B36_DIR, DATA_DIR_B36, LOGITS_DIR_B36, OUT_DIR_B36]:
        Path(d).mkdir(parents=True, exist_ok=True)

    with open(Path(DATA_DIR_B36) / "forbidden_q4.pkl", "rb") as fh:
        forb = pickle.load(fh)
    forb_sha: set[str] = forb["sha"]
    forb_win: set[bytes] = forb["win32"]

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
    print(f"[b2] Teacher Qwen4-35B FP8 loaded in {load_s}s", flush=True)

    # Sanity check exact prompt_logprobs[k] indexing (must predict token[k], ZERO off-by-one shift!)
    sanity_str = "The capital of France is Paris."
    sanity_ids = tok_q4.encode(sanity_str, add_special_tokens=False)
    paris_id = tok_q4.encode(" Paris", add_special_tokens=False)[0]
    paris_pos = sanity_ids.index(paris_id)
    sanity_out = llm.generate(
        [TokensPrompt(prompt_token_ids=sanity_ids)],
        sampling_params=SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=64),
        use_tqdm=False,
    )[0]
    plp_at_paris = sanity_out.prompt_logprobs[paris_pos]
    top1_at_paris = max(plp_at_paris.items(), key=lambda kv: float(getattr(kv[1], "logprob", kv[1])))[0]
    if int(top1_at_paris) != int(paris_id):
        raise RuntimeError(
            f"prompt_logprobs indexing check failed! expected top1={paris_id} at pos={paris_pos}, got={top1_at_paris}"
        )
    print(f"[b2] prompt_logprobs=64 alignment check PASSED (pos={paris_pos}, top1={top1_at_paris})", flush=True)

    # -----------------------------------------------------------------------
    # Step 1: Teacher generation & verification
    # -----------------------------------------------------------------------
    SYS_FIN = (
        "You are a precise bilingual financial analyst. Write 2 to 4 concise step-by-step calculation "
        "or reasoning lines (total response under 150 words). For numeric or multiple-choice questions, "
        "ALWAYS finish with ONLY the final number or single option letter alone on the very last line."
    )
    SYS_COD = (
        "You are an expert software engineer. For Python implementation tasks, output clean, complete, "
        "bug-free Python code inside a single ```python``` block without unnecessary prose. For technical "
        "questions or multiple-choice items, explain concisely in 2 to 4 steps and put only the final letter "
        "on the very last line if multiple-choice."
    )

    t_gen0 = time.perf_counter()
    final_rows_by_domain: dict[str, list[dict[str, Any]]] = {}
    gen_stats: dict[str, Any] = {}

    for domain, raw_name, sys_prompt, max_tok in [
        ("FINANZAS", "pilot_raw_finanzas.jsonl", SYS_FIN, 280),
        ("CODIFICACION", "pilot_raw_codificacion.jsonl", SYS_COD, 640),
    ]:
        raw_items = [
            json.loads(line)
            for line in (Path(DATA_DIR_B36) / raw_name).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        to_gen = [it for it in raw_items if it.get("needs_teacher_gen", True)]
        already = [it for it in raw_items if not it.get("needs_teacher_gen", True)]

        gen_map: dict[str, str] = {}
        sp = SamplingParams(temperature=0.0, top_p=1.0, seed=1234, max_tokens=max_tok)
        for start in range(0, len(to_gen), 256):
            batch = to_gen[start : start + 256]
            chats = [[{"role": "system", "content": sys_prompt}] + it["messages"] for it in batch]
            outs = llm.chat(
                chats,
                sampling_params=sp,
                chat_template_kwargs={"enable_thinking": False},
                use_tqdm=False,
            )
            for it, o in zip(batch, outs):
                cand = o.outputs[0]
                gen_map[it["id"]] = (cand.text or "", cand.finish_reason)
            print(f"[b2:gen] {domain} done={min(start + 256, len(to_gen))}/{len(to_gen)}", flush=True)

        drop_counts = collections.Counter()
        verified: list[dict[str, Any]] = []

        # Combine already-answered items and freshly generated & verified items
        for it in already:
            ans = it["messages"][-1]["content"].strip()
            if "<think>" in ans or "</think>" in ans:
                drop_counts["already_inline_think"] += 1
                continue
            full_t = "\n".join(f"{m['role']}: {m['content']}" for m in it["messages"])
            q4_full = tok_q4(_norm_text(full_t), add_special_tokens=False)["input_ids"]
            if _sha256_norm(full_t) in forb_sha or (_token_windows_from_ids(q4_full, 32) & forb_win):
                drop_counts["post_gen_contam"] += 1
                continue
            try:
                aligned = KL.build_aligned_teacher_student_pair(tok_q4, tok_q35, it["messages"], ans)
            except Exception:
                drop_counts["tok_align_err"] += 1
                continue
            if len(aligned["student_input_ids"]) > max_seq_len:
                drop_counts["seq_gt_max"] += 1
                continue
            user_only = [m for m in it["messages"] if m["role"] != "assistant"]
            it_clean = {**it, "messages": user_only + [{"role": "assistant", "content": ans}], "_aligned": aligned}
            verified.append(it_clean)

        for it in to_gen:
            txt_raw, fin_reason = gen_map[it["id"]]
            ans = _strip_think(txt_raw).strip()
            if not ans or len(ans) < 1:
                drop_counts["empty"] += 1
                continue
            if fin_reason != "stop":
                drop_counts["non_stop_finish"] += 1
                continue
            if "<think>" in ans or "</think>" in ans:
                drop_counts["stray_think_tag"] += 1
                continue
            if _rep_rate_4gram(ans) > 0.25:
                drop_counts["high_rep_rate"] += 1
                continue

            gkind = it.get("gold_kind")
            egold = it.get("exact_gold")
            if gkind == "numeric":
                if not _score_numeric(ans, str(egold), rel_tol=0.015):
                    drop_counts["wrong_numeric_gold"] += 1
                    continue
            elif gkind == "mc":
                pred_l = _extract_mc_letter(ans, n_options=10)
                if pred_l != str(egold).strip().upper():
                    drop_counts["wrong_mc_gold"] += 1
                    continue
            elif gkind == "python_ast":
                code = _extract_python_code(ans)
                if not code or len(code) < 12:
                    drop_counts["empty_code"] += 1
                    continue
                try:
                    ast.parse(code)
                except SyntaxError:
                    drop_counts["syntax_error_ast"] += 1
                    continue

            user_only = [m for m in it["messages"] if m["role"] != "assistant"]
            new_msgs = user_only + [{"role": "assistant", "content": ans}]
            full_t = "\n".join(f"{m['role']}: {m['content']}" for m in new_msgs)
            q4_full = tok_q4(_norm_text(full_t), add_special_tokens=False)["input_ids"]
            if _sha256_norm(full_t) in forb_sha or (_token_windows_from_ids(q4_full, 32) & forb_win):
                drop_counts["post_gen_contam"] += 1
                continue
            try:
                aligned = KL.build_aligned_teacher_student_pair(tok_q4, tok_q35, it["messages"], ans)
            except Exception:
                drop_counts["tok_align_err"] += 1
                continue
            if len(aligned["student_input_ids"]) > max_seq_len:
                drop_counts["seq_gt_max"] += 1
                continue
            verified.append({**it, "messages": new_msgs, "_aligned": aligned})

        # Deterministic cap preserving bilingual balance cleanly
        if len(verified) > max_keep_per_domain:
            verified = verified[:max_keep_per_domain]

        final_rows_by_domain[domain] = verified
        gen_stats[domain] = {
            "raw_input": len(raw_items),
            "fresh_generated": len(to_gen),
            "already_answered": len(already),
            "verified_kept": len(verified),
            "dropped": dict(drop_counts),
            "by_lang": dict(collections.Counter(r["lang"] for r in verified)),
            "by_task_style": dict(collections.Counter(r["task_style"] for r in verified)),
            "avg_assistant_tok": round(
                sum(r["_aligned"]["assistant_len"] for r in verified) / max(len(verified), 1), 2
            ),
        }
        print(f"[b2:filter] {domain} -> {gen_stats[domain]}", flush=True)

    gen_and_filter_s = round(time.perf_counter() - t_gen0, 3)

    # -----------------------------------------------------------------------
    # Step 2: Top-64 Teacher Logits Extraction (exact assistant tokens only)
    # -----------------------------------------------------------------------
    t_cache0 = time.perf_counter()
    cache_stats: dict[str, Any] = {}

    for domain in ("FINANZAS", "CODIFICACION"):
        rows = final_rows_by_domain[domain]
        sp_plp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=64)

        all_idx_chunks = []
        all_val_chunks = []
        meta_examples = []
        tok_offset = 0

        for start in range(0, len(rows), 64):
            batch = rows[start : start + 64]
            prompts = [TokensPrompt(prompt_token_ids=r["_aligned"]["teacher_input_ids"]) for r in batch]
            outs = llm.generate(prompts, sampling_params=sp_plp, use_tqdm=False)

            batch_idx_list = []
            batch_val_list = []
            for r, o in zip(batch, outs):
                al = r["_aligned"]
                p4_len = al["prompt_len_q4"]
                m_len = al["assistant_len"]
                plps = o.prompt_logprobs[p4_len : p4_len + m_len]
                if len(plps) != m_len:
                    raise RuntimeError(f"Expected {m_len} prompt_logprobs, got {len(plps)} for {r['id']}")

                ex_idx = []
                ex_val = []
                for step_d in plps:
                    items = []
                    for tid, lobj in step_d.items():
                        lp = float(getattr(lobj, "logprob", lobj))
                        items.append((lp, int(tid)))
                    items.sort(key=lambda x: x[0], reverse=True)
                    top64 = items[:64]
                    while len(top64) < 64:
                        top64.append((-100.0, 0))
                    ex_val.append([x[0] for x in top64])
                    ex_idx.append([x[1] for x in top64])

                arr_idx = torch.tensor(ex_idx, dtype=torch.int32)
                arr_val = torch.tensor(ex_val, dtype=torch.float16)
                batch_idx_list.append(arr_idx)
                batch_val_list.append(arr_val)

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

            all_idx_chunks.append(torch.cat(batch_idx_list, dim=0))
            all_val_chunks.append(torch.cat(batch_val_list, dim=0))
            if (start // 64) % 8 == 0 or (start + 64) >= len(rows):
                print(
                    f"[b2:topk] {domain} done={min(start + 64, len(rows))}/{len(rows)} asst_toks={tok_offset}",
                    flush=True,
                )

        topk_indices = torch.cat(all_idx_chunks, dim=0).contiguous()
        topk_values = torch.cat(all_val_chunks, dim=0).contiguous()
        assert topk_indices.shape == (tok_offset, 64)
        assert topk_values.shape == (tok_offset, 64)

        pt_path = Path(LOGITS_DIR_B36) / f"{domain.lower()}.pt"
        torch.save(
            {
                "domain": domain,
                "topk": 64,
                "n_examples": len(meta_examples),
                "n_assistant_tokens": tok_offset,
                "examples": meta_examples,
                "topk_indices": topk_indices,
                "topk_values": topk_values,
            },
            pt_path,
        )

        # Persist clean text JSONL alongside for auditability
        clean_jsonl = Path(DATA_DIR_B36) / f"train_{domain.lower()}.jsonl"
        with clean_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(
                    json.dumps({k: v for k, v in r.items() if k != "_aligned"}, ensure_ascii=False) + "\n"
                )

        cache_stats[domain] = {
            "n_examples": len(meta_examples),
            "n_assistant_tokens": int(tok_offset),
            "pt_size_mb": round(pt_path.stat().st_size / (1024 * 1024), 2),
            "pt_path": str(pt_path),
            "clean_jsonl_path": str(clean_jsonl),
        }

    cache_s = round(time.perf_counter() - t_cache0, 3)
    wall_s = round(time.perf_counter() - t_total, 3)
    est_usd = round((wall_s / 3600.0) * RATE_USD_H["H200"], 4)

    meta = {
        "schema": "b3_6.teacher_cache_meta.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "teacher_model": "Qwen/Qwen4-35B-A3B",
        "teacher_snapshot": TEACHER_SNAP_READONLY,
        "gpu": "H200",
        "rate_usd_h": RATE_USD_H["H200"],
        "quantization": "fp8",
        "load_s": load_s,
        "gen_and_filter_s": gen_and_filter_s,
        "cache_topk_s": cache_s,
        "container_wall_s": wall_s,
        "est_usd": est_usd,
        "total_cache_mb": round(sum(c["pt_size_mb"] for c in cache_stats.values()), 2),
        "gen_stats": gen_stats,
        "cache_stats": cache_stats,
    }
    (Path(OUT_DIR_B36) / "teacher_cache_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    vol.commit()
    return meta


@app.function(
    image=vllm_image,
    volumes={MNT: vol},
    gpu="H200",
    memory=65536,
    timeout=540,
    retries=0,
    max_containers=1,
)
def b2_topup_cod(target_total: int = 2150, max_seq_len: int = 1792) -> dict[str, Any]:
    """Top up CODIFICACION from remaining unused raw prompts using concise code-only instruction (`max_tokens=960`)."""
    import sys
    sys.path.insert(0, "/bundle")
    import kl_loss_lib as KL

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    t_total = time.perf_counter()
    vol.reload()

    with open(Path(DATA_DIR_B36) / "forbidden_q4.pkl", "rb") as fh:
        forb = pickle.load(fh)
    forb_sha: set[str] = forb["sha"]
    forb_win: set[bytes] = forb["win32"]

    tok_q4 = AutoTokenizer.from_pretrained(TEACHER_SNAP_READONLY, trust_remote_code=True)
    tok_q35 = AutoTokenizer.from_pretrained(STUDENT_LOCAL_DIR, trust_remote_code=False)

    existing_rows = [
        json.loads(ln)
        for ln in (Path(DATA_DIR_B36) / "train_codificacion.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    existing_ids = {r["id"] for r in existing_rows}
    need_n = max(0, target_total - len(existing_rows))

    raw_items = [
        json.loads(ln)
        for ln in (Path(DATA_DIR_B36) / "pilot_raw_codificacion.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    cands = [
        r for r in raw_items
        if r["id"] not in existing_ids and r.get("gold_kind") == "python_ast"
    ]
    print(f"[b2_topup] existing={len(existing_rows)} need={need_n} unused_python_cands={len(cands)}", flush=True)

    llm = LLM(
        model=TEACHER_SNAP_READONLY,
        tokenizer=TEACHER_SNAP_READONLY,
        trust_remote_code=True,
        quantization="fp8",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        max_logprobs=64,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )

    SYS_COD_CONCISE = (
        "Output ONLY a clean, self-contained, bug-free Python solution inside a single ```python``` block. "
        "Do NOT include surrounding tutorial prose, lengthy explanations, or verbose example suites."
    )
    sp = SamplingParams(temperature=0.0, top_p=1.0, seed=1234, max_tokens=960)
    gen_map: dict[str, tuple[str, str]] = {}
    for start in range(0, len(cands), 256):
        batch = cands[start : start + 256]
        chats = [[{"role": "system", "content": SYS_COD_CONCISE}] + it["messages"] for it in batch]
        outs = llm.chat(chats, sampling_params=sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        for it, o in zip(batch, outs):
            gen_map[it["id"]] = (o.outputs[0].text or "", o.outputs[0].finish_reason)

    added: list[dict[str, Any]] = []
    drops = collections.Counter()
    for it in cands:
        if len(added) >= need_n:
            break
        txt_raw, fin_reason = gen_map[it["id"]]
        ans = _strip_think(txt_raw).strip()
        if not ans or fin_reason != "stop" or "<think>" in ans or "</think>" in ans or _rep_rate_4gram(ans) > 0.25:
            drops["gen_invalid"] += 1
            continue
        code = _extract_python_code(ans)
        if not code or len(code) < 12:
            drops["empty_code"] += 1
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            drops["ast_err"] += 1
            continue
        user_only = [m for m in it["messages"] if m["role"] != "assistant"]
        new_msgs = user_only + [{"role": "assistant", "content": ans}]
        full_t = "\n".join(f"{m['role']}: {m['content']}" for m in new_msgs)
        q4_full = tok_q4(_norm_text(full_t), add_special_tokens=False)["input_ids"]
        if _sha256_norm(full_t) in forb_sha or (_token_windows_from_ids(q4_full, 32) & forb_win):
            drops["contam"] += 1
            continue
        try:
            aligned = KL.build_aligned_teacher_student_pair(tok_q4, tok_q35, it["messages"], ans)
        except Exception:
            drops["tok_align"] += 1
            continue
        if len(aligned["student_input_ids"]) > max_seq_len:
            drops["too_long"] += 1
            continue
        added.append({**it, "messages": new_msgs, "_aligned": aligned})

    # Extract Top-64 logits for `added` and merge cleanly into codificacion.pt
    pt_path = Path(LOGITS_DIR_B36) / "codificacion.pt"
    old_pt = torch.load(pt_path, map_location="cpu", weights_only=False)
    tok_offset = int(old_pt["n_assistant_tokens"])
    new_idx_chunks = [old_pt["topk_indices"]]
    new_val_chunks = [old_pt["topk_values"]]
    examples = list(old_pt["examples"])

    sp_plp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=64)
    for start in range(0, len(added), 64):
        batch = added[start : start + 64]
        prompts = [TokensPrompt(prompt_token_ids=r["_aligned"]["teacher_input_ids"]) for r in batch]
        outs = llm.generate(prompts, sampling_params=sp_plp, use_tqdm=False)
        b_idx, b_val = [], []
        for r, o in zip(batch, outs):
            al = r["_aligned"]
            p4_len, m_len = al["prompt_len_q4"], al["assistant_len"]
            plps = o.prompt_logprobs[p4_len : p4_len + m_len]
            ex_idx, ex_val = [], []
            for step_d in plps:
                items = sorted(((float(getattr(v, "logprob", v)), int(k)) for k, v in step_d.items()), reverse=True)[:64]
                while len(items) < 64:
                    items.append((-100.0, 0))
                ex_val.append([x[0] for x in items])
                ex_idx.append([x[1] for x in items])
            b_idx.append(torch.tensor(ex_idx, dtype=torch.int32))
            b_val.append(torch.tensor(ex_val, dtype=torch.float16))
            examples.append(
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
        new_idx_chunks.append(torch.cat(b_idx, dim=0))
        new_val_chunks.append(torch.cat(b_val, dim=0))

    merged_idx = torch.cat(new_idx_chunks, dim=0).contiguous()
    merged_val = torch.cat(new_val_chunks, dim=0).contiguous()
    torch.save(
        {
            "domain": "CODIFICACION",
            "topk": 64,
            "n_examples": len(examples),
            "n_assistant_tokens": tok_offset,
            "examples": examples,
            "topk_indices": merged_idx,
            "topk_values": merged_val,
        },
        pt_path,
    )

    merged_rows = existing_rows + [{k: v for k, v in r.items() if k != "_aligned"} for r in added]
    clean_jsonl = Path(DATA_DIR_B36) / "train_codificacion.jsonl"
    with clean_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for r in merged_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    wall_s = round(time.perf_counter() - t_total, 3)
    est_usd = round((wall_s / 3600.0) * RATE_USD_H["H200"], 4)
    meta = {
        "schema": "b3_6.teacher_cod_topup.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": "H200",
        "rate_usd_h": RATE_USD_H["H200"],
        "old_examples": len(existing_rows),
        "added_examples": len(added),
        "new_total_examples": len(examples),
        "new_total_assistant_tokens": int(tok_offset),
        "pt_size_mb": round(pt_path.stat().st_size / (1024 * 1024), 2),
        "drops": dict(drops),
        "container_wall_s": wall_s,
        "est_usd": est_usd,
    }
    (Path(OUT_DIR_B36) / "teacher_cod_topup_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    vol.commit()
    return meta


# ---------------------------------------------------------------------------
# BLOCK 3: Train A/B LoRAs (Sequence-SFT vs Top-64 KL) on 1x L40S
# ---------------------------------------------------------------------------
@app.function(
    image=train_image,
    volumes={MNT: vol},
    gpu="L40S",
    timeout=3900,
    retries=0,
    max_containers=1,
)
def b3_train_loras(
    epochs: int = 2,
    micro_batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 2e-4,
    alpha_kl: float = 0.5,
    temp_kl: float = 2.0,
    max_budget_usd: float = 2.25,
) -> dict[str, Any]:
    """Train r=32 alpha=64 LoRAs over all 248 validated modules (attn+GDN+MLP) on Qwen/Qwen3.5-4B BF16.

    1. Runs exact A/B on FINANZAS (lora_finanzas_sft vs lora_finanzas_kl) using identical data/order/seed.
    2. Checks remaining USD budget inside $2.25:
       - If time allows (<60% budget used), runs exact A/B on CODIFICACION (sft + kl).
       - Otherwise runs the winning loss type from FINANZAS for CODIFICACION.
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
    for d in [LORAS_DIR_B36, OUT_DIR_B36]:
        Path(d).mkdir(parents=True, exist_ok=True)

    max_wall_s = (max_budget_usd / RATE_USD_H["L40S"]) * 3600.0 - 120.0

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
            out = self.base(x)
            delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
            return out + delta

    print(f"[b3] Loading Qwen/Qwen3.5-4B BF16 onto L40S from {STUDENT_LOCAL_DIR}...", flush=True)
    t_load = time.perf_counter()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        STUDENT_LOCAL_DIR,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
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

    if len(wrapped) != 248:
        raise RuntimeError(f"Expected exactly 248 LoRA modules (S0-B validated), got {len(wrapped)}")

    # Guarantee input grad propagation through gradient-checkpointed blocks
    emb = model.get_input_embeddings()
    if emb is not None:
        emb.register_forward_hook(lambda _m, _inp, out: out.requires_grad_(True) if isinstance(out, torch.Tensor) else out)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    backbone = model.model
    lm_head = model.lm_head
    load_s = round(time.perf_counter() - t_load, 3)

    # 1-batch forward parity & micro-backward check (catches fla / checkpointing incompatibilities in <2s)
    test_in = torch.tensor([[100, 200, 300, 400, 500, 600, 700, 800]], device="cuda:0", dtype=torch.long)
    test_am = torch.ones_like(test_in)
    with torch.no_grad():
        h_bb0 = backbone(input_ids=test_in, attention_mask=test_am, use_cache=False).last_hidden_state
        l_sliced = lm_head(h_bb0[:, :-1, :])
        l_full = model(input_ids=test_in, attention_mask=test_am, use_cache=False).logits[:, :-1, :]
        max_diff = float((l_sliced - l_full).abs().max().item())
        if max_diff > 0.05:
            raise RuntimeError(f"Backbone+lm_head mismatch vs full model: max_diff={max_diff}")
    h_chk = backbone(input_ids=test_in, attention_mask=test_am, use_cache=False).last_hidden_state[:, :-1, :]
    loss_chk = lm_head(h_chk).sum()
    loss_chk.backward()
    nz_grads = sum(1 for p in wrapped.values() for x in (p.lora_A, p.lora_B) if x.grad is not None and x.grad.abs().sum().item() > 0)
    if nz_grads == 0:
        raise RuntimeError("Micro-backward check produced zero LoRA gradients!")
    for p in wrapped.values():
        p.lora_A.grad = None
        p.lora_B.grad = None
    print(f"[b3] Model loaded in {load_s}s | wrapped={len(wrapped)} modules | max_diff={max_diff:.5f} | nz_lora_grads={nz_grads}/496", flush=True)

    target_modules_leaf = sorted({k.rsplit(".", 1)[-1] for k in wrapped.keys()})
    lora_params = []
    for lm in wrapped.values():
        lora_params.extend([lm.lora_A, lm.lora_B])

    def export_lora(run_name: str) -> dict[str, Any]:
        out_dir = Path(LORAS_DIR_B36) / run_name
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
            "target_modules": target_modules_leaf,
            "base_model_name_or_path": STUDENT_LOCAL_DIR,
        }
        (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        vol.commit()
        return {
            "dir": str(out_dir),
            "n_tensors": len(tensors),
            "size_mib": round((out_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2),
        }

    def train_one(domain: str, mode: str, pt_data: dict[str, Any]) -> dict[str, Any]:
        run_name = f"lora_{domain.lower()}_{mode}"
        use_kl = (mode == "kl")
        alpha = alpha_kl if use_kl else 0.0

        # Deterministic exact weight reset across SFT vs KL A/B!
        for idx_m, (_, lm) in enumerate(sorted(wrapped.items())):
            lm.reset_lora(seed=1234 + idx_m)

        torch.cuda.reset_peak_memory_stats()
        exs = pt_data["examples"]
        all_topk_idx = pt_data["topk_indices"]
        all_topk_val = pt_data["topk_values"]

        # Build bucketed micro-batches (identical deterministic order for SFT and KL!)
        rng = random.Random(1234)
        n_ex = len(exs)
        batches_all: list[list[int]] = []
        for ep in range(epochs):
            order = list(range(n_ex))
            rng.shuffle(order)
            # Sort in 64-example buckets to minimize right-padding waste while keeping randomness
            ep_batches = []
            for b_start in range(0, n_ex, 64):
                chunk = sorted(order[b_start : b_start + 64], key=lambda idx: len(exs[idx]["student_input_ids"]))
                for m_start in range(0, len(chunk), micro_batch_size):
                    ep_batches.append(chunk[m_start : m_start + micro_batch_size])
            rng.shuffle(ep_batches)
            batches_all.extend(ep_batches)

        # Group into optimizer steps of `grad_accum`
        total_opt_steps = max(1, len(batches_all) // grad_accum)
        warmup_steps = max(5, int(round(0.06 * total_opt_steps)))
        min_lr_ratio = 0.05

        optimizer = torch.optim.AdamW(lora_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

        def get_lr(step_i: int) -> float:
            if step_i < warmup_steps:
                return lr * float(step_i + 1) / float(warmup_steps)
            prog = float(step_i - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            cos_f = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            return lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_f)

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

            batch_tk_idx = []
            batch_tk_val = []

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
                if use_kl:
                    batch_tk_idx.append(all_topk_idx[t_off : t_off + m_len])
                    batch_tk_val.append(all_topk_val[t_off : t_off + m_len])

            input_ids = input_ids.to("cuda:0", non_blocking=True)
            attn_mask = attn_mask.to("cuda:0", non_blocking=True)
            labels = labels.to("cuda:0", non_blocking=True)

            shift_labels = labels[:, 1:]
            active_mask = shift_labels.ne(-100)
            active_targets = shift_labels[active_mask]

            # Forward through backbone -> slice assistant tokens BEFORE lm_head!
            bb_out = backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            shift_hidden = bb_out.last_hidden_state[:, :-1, :]
            active_hidden = shift_hidden[active_mask]
            active_logits = lm_head(active_hidden)

            if use_kl:
                tk_idx = torch.cat(batch_tk_idx, dim=0).to("cuda:0", non_blocking=True)
                tk_val = torch.cat(batch_tk_val, dim=0).to("cuda:0", non_blocking=True)
                assert tk_idx.shape[0] == active_targets.shape[0], (
                    f"Active target alignment mismatch: {tk_idx.shape[0]} vs {active_targets.shape[0]}"
                )
            else:
                tk_idx, tk_val = None, None

            loss, metrics = KL.compute_hybrid_kl_top64_loss(
                active_logits,
                active_targets,
                topk_indices=tk_idx,
                topk_values=tk_val,
                alpha=alpha,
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
                if not math.isfinite(grad_norm) or (opt_step == 0 and grad_norm == 0.0):
                    raise RuntimeError(f"Bad grad_norm={grad_norm} at opt_step={opt_step} in {run_name}")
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
                    print(f"[b3:{run_name}] {pt}", flush=True)
                acc_ce, acc_kl, acc_tot, acc_n = 0.0, 0.0, 0.0, 0

        train_s = round(time.perf_counter() - t_run, 3)
        peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        saved_info = export_lora(run_name)
        return {
            "run_name": run_name,
            "domain": domain,
            "mode": mode,
            "alpha_kl": alpha,
            "temp_kl": temp_kl,
            "epochs": epochs,
            "opt_steps": opt_step,
            "examples": n_ex,
            "assistant_tokens_seen": int(tot_tokens_seen),
            "train_s": train_s,
            "asst_tok_per_s": round(tot_tokens_seen / max(train_s, 1e-6), 1),
            "peak_vram_gib": peak_vram_gib,
            "curve": curve,
            "saved": saved_info,
        }

    runs_meta: dict[str, Any] = {}

    # 1) Mandatory FINANZAS A/B (identical data & steps)
    fin_pt = torch.load(Path(LOGITS_DIR_B36) / "finanzas.pt", map_location="cpu", weights_only=False)
    fin_asst_toks = int(fin_pt["n_assistant_tokens"])
    runs_meta["lora_finanzas_sft"] = train_one("FINANZAS", "sft", fin_pt)
    runs_meta["lora_finanzas_kl"] = train_one("FINANZAS", "kl", fin_pt)
    del fin_pt

    # 2) Budget check for CODIFICACION (run KL first, then SFT if remaining wall-clock time fits inside $2.25)
    avg_fin_s = 0.5 * (
        runs_meta["lora_finanzas_sft"]["train_s"] + runs_meta["lora_finanzas_kl"]["train_s"]
    )
    cod_pt = torch.load(Path(LOGITS_DIR_B36) / "codificacion.pt", map_location="cpu", weights_only=False)
    cod_asst_toks = int(cod_pt["n_assistant_tokens"])
    est_cod_s = avg_fin_s * max(1.0, float(cod_asst_toks) / float(max(fin_asst_toks, 1)))
    if (time.perf_counter() - t_total + 1.05 * est_cod_s) <= max_wall_s:
        runs_meta["lora_codificacion_kl"] = train_one("CODIFICACION", "kl", cod_pt)
        actual_cod_s = runs_meta["lora_codificacion_kl"]["train_s"]
        if (time.perf_counter() - t_total + 1.15 * actual_cod_s) <= max_wall_s:
            runs_meta["lora_codificacion_sft"] = train_one("CODIFICACION", "sft", cod_pt)
        else:
            print(f"[b3] Skipping lora_codificacion_sft to protect $2.25 cap (elapsed={time.perf_counter()-t_total:.1f}s, actual_cod_s={actual_cod_s:.1f}s)", flush=True)
    else:
        print(f"[b3] Tight budget check: running lora_codificacion_kl only (est_cod_s={est_cod_s:.1f}s)", flush=True)
        runs_meta["lora_codificacion_kl"] = train_one("CODIFICACION", "kl", cod_pt)
    del cod_pt

    wall_s = round(time.perf_counter() - t_total, 3)
    est_usd = round((wall_s / 3600.0) * RATE_USD_H["L40S"], 4)

    summary = {
        "schema": "b3_6.train_pilot_meta.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "student_model": STUDENT_MODEL_ID,
        "gpu": "L40S",
        "rate_usd_h": RATE_USD_H["L40S"],
        "r": 32,
        "lora_alpha": 64,
        "n_lora_modules": len(wrapped),
        "load_s": load_s,
        "container_wall_s": wall_s,
        "est_usd": est_usd,
        "runs": runs_meta,
    }
    (Path(OUT_DIR_B36) / "train_pilot_meta.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    vol.commit()
    return summary


# ---------------------------------------------------------------------------
# BLOCK 4: Live Multi-LoRA Evaluation on 1x L4 + Composite B1-pilot
# ---------------------------------------------------------------------------
@app.function(
    image=vllm_image,
    volumes={MNT: vol},
    gpu="L4",
    timeout=2400,
    retries=0,
    max_containers=1,
)
def b4_eval_multi_lora(
    phase: str = "ab",
    fin_winner: str = "lora_finanzas_kl",
    cod_winner: str = "lora_codificacion_kl",
    batch_size: int = 256,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Evaluate all trained LoRAs concurrently on 1x L4 FP8 (`--enable-lora --max-loras 4`).

    phase="ab": Evaluates each trained LoRA individually on unmodified gen_pack.jsonl prompts:
      - FINANZAS LoRAs: FinQA (300) + MMLU-ProX ES (400) + HumanEval (164) + escritura (48) = 912 items
      - CODIFICACION LoRAs: HumanEval (164) + MBPP (257) + FinQA (300) + HEAD-QA ES (400) + escritura (48) = 1,169 items
    phase="composite": Evaluates full 2,195-item routed B1-pilot (FINANZAS -> fin_winner, CODIFICACION -> cod_winner, rest -> base).
    """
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
    sampling_cfgs = header["sampling"]
    sampling_by_kind = header["sampling_by_kind"]

    avail_loras: dict[str, str] = {}
    for name in ("lora_finanzas_sft", "lora_finanzas_kl", "lora_codificacion_sft", "lora_codificacion_kl"):
        p = Path(LORAS_DIR_B36) / name
        if (p / "adapter_model.safetensors").is_file():
            avail_loras[name] = str(p)
    if not avail_loras:
        raise RuntimeError(f"No trained LoRAs found under {LORAS_DIR_B36}")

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
        max_loras=4,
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

    lora_reqs = {
        name: LoRARequest(name, idx + 1, path)
        for idx, (name, path) in enumerate(sorted(avail_loras.items()))
    }

    def render_prompt(msgs: list[dict[str, str]]) -> str:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def eval_subset(rung_name: str, items_sub: list[dict[str, Any]], req_fn) -> tuple[dict[str, Any], bytes]:
        by_prof: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for it in items_sub:
            prof = sampling_by_kind.get(it["kind"], "default")
            by_prof[prof].append(it)

        preds = []
        tot_ctok = 0
        t_eval = time.perf_counter()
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
                prompts_str = [render_prompt(it["messages"]) for it in batch]
                reqs = [req_fn(it) for it in batch]
                try:
                    outs = llm.generate(prompts_str, sampling_params=sp, lora_request=reqs, use_tqdm=False)
                except Exception as mix_exc:
                    # Fallback if mixed [LoRARequest, None] in one generate() call raises
                    print(f"[b4] mixed lora_request fallback ({mix_exc}); grouping sub-batches", flush=True)
                    groups: dict[str, list[int]] = collections.defaultdict(list)
                    for idx_b, rq in enumerate(reqs):
                        groups[rq.lora_name if rq is not None else "__base__"].append(idx_b)
                    outs = [None] * len(batch)
                    for g_indices in groups.values():
                        g_prompts = [prompts_str[i] for i in g_indices]
                        g_req = reqs[g_indices[0]]
                        g_outs = llm.generate(g_prompts, sampling_params=sp, lora_request=g_req, use_tqdm=False)
                        for idx_b, go in zip(g_indices, g_outs):
                            outs[idx_b] = go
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
                            "rung": rung_name,
                            "profile": prof,
                            "text": cand.text,
                            "finish_reason": cand.finish_reason,
                            "prompt_tokens": len(o.prompt_token_ids or []),
                            "completion_tokens": ctok,
                        }
                    )
        dt = round(time.perf_counter() - t_eval, 3)
        order_idx = {it["id"]: idx for idx, it in enumerate(pack)}
        preds.sort(key=lambda r: order_idx.get(r["id"], 999999))
        raw_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n").encode("utf-8")
        sha = hashlib.sha256(raw_bytes).hexdigest()
        (Path(OUT_DIR_B36) / f"gen_{rung_name}.jsonl").write_bytes(raw_bytes)
        info = {
            "rung": rung_name,
            "items": len(preds),
            "completion_tokens": tot_ctok,
            "eval_s": dt,
            "tok_per_s": round(tot_ctok / max(dt, 1e-6), 2),
            "sha256": sha,
        }
        print(f"[b4] {info}", flush=True)
        return info, gzip.compress(raw_bytes, compresslevel=6)

    outputs_meta: dict[str, Any] = {}
    outputs_gz: dict[str, bytes] = {}

    if phase == "ab":
        fin_items = [it for it in pack if it["suite"] in ("finqa", "mmlu_prox_es", "humaneval", "escritura")]
        cod_items = [it for it in pack if it["suite"] in ("humaneval", "mbpp", "finqa", "headqa_es", "escritura")]

        for lname in ("lora_finanzas_sft", "lora_finanzas_kl"):
            if lname in lora_reqs:
                req = lora_reqs[lname]
                inf, gz = eval_subset(lname, fin_items, lambda _it, rq=req: rq)
                outputs_meta[lname] = inf
                outputs_gz[lname] = gz

        for lname in ("lora_codificacion_sft", "lora_codificacion_kl"):
            if lname in lora_reqs:
                req = lora_reqs[lname]
                inf, gz = eval_subset(lname, cod_items, lambda _it, rq=req: rq)
                outputs_meta[lname] = inf
                outputs_gz[lname] = gz

    elif phase == "composite":
        req_fin = None if fin_winner in ("base", "none", "") else lora_reqs[fin_winner]
        req_cod = None if cod_winner in ("base", "none", "") else lora_reqs[cod_winner]

        def route_fn(it: dict[str, Any]):
            if it["domain"] == "FINANZAS":
                return req_fin
            if it["domain"] == "CODIFICACION":
                return req_cod
            return None

        inf, gz = eval_subset("b1_pilot", pack, route_fn)
        outputs_meta["b1_pilot"] = inf
        outputs_gz["b1_pilot"] = gz
    else:
        raise ValueError(f"Unknown phase={phase}")

    wall_s = round(time.perf_counter() - t_total, 3)
    est_usd = round((wall_s / 3600.0) * RATE_USD_H["L4"], 4)

    summary = {
        "schema": f"b3_6.b4_eval_{phase}.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "gpu": "L4",
        "rate_usd_h": RATE_USD_H["L4"],
        "quantization": "fp8",
        "available_loras": sorted(avail_loras.keys()),
        "load_s": load_s,
        "container_wall_s": wall_s,
        "est_usd": est_usd,
        "evals": outputs_meta,
    }
    (Path(OUT_DIR_B36) / f"b4_eval_{phase}_meta.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    vol.commit()
    return summary, outputs_gz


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
def main(
    mode: str = "b1-brief-cot",
    fin_winner: str = "lora_finanzas_kl",
    cod_winner: str = "lora_codificacion_kl",
    batch_size: int = 256,
) -> None:
    ARTIFACTS_LOCAL.mkdir(parents=True, exist_ok=True)

    if mode == "b1-brief-cot":
        meta, gz_bytes = b1_brief_cot_eval.remote(batch_size=batch_size)
        raw_bytes = gzip.decompress(gz_bytes)
        if hashlib.sha256(raw_bytes).hexdigest() != meta["pred_sha256"]:
            raise RuntimeError("SHA mismatch on b1_brief_cot")
        (ARTIFACTS_LOCAL / "gen_b_virgin_brief_cot.jsonl").write_bytes(raw_bytes)
        (ARTIFACTS_LOCAL / "gen_b_virgin_brief_cot_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _append_ledger(
            {
                "ts_utc": meta["timestamp_utc"],
                "phase": "phase2_b1_brief_cot",
                "gpu": "L4",
                "rate_usd_h": meta["rate_usd_h"],
                "wall_s": meta["container_wall_s"],
                "est_usd": meta["est_usd"],
                "status": "ok",
                "notes": f"items={meta['items']}, comp_tok={meta['completion_tokens_total']}",
            }
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    if mode == "b2-teacher-cache":
        meta = b2_teacher_cache.remote()
        (ARTIFACTS_LOCAL / "teacher_cache_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _append_ledger(
            {
                "ts_utc": meta["timestamp_utc"],
                "phase": "phase2_b2_teacher_cache",
                "gpu": "H200",
                "rate_usd_h": meta["rate_usd_h"],
                "wall_s": meta["container_wall_s"],
                "est_usd": meta["est_usd"],
                "status": "ok",
                "notes": (
                    f"fin={meta['cache_stats']['FINANZAS']['n_examples']}({meta['cache_stats']['FINANZAS']['n_assistant_tokens']}tok), "
                    f"cod={meta['cache_stats']['CODIFICACION']['n_examples']}({meta['cache_stats']['CODIFICACION']['n_assistant_tokens']}tok), "
                    f"cache_mb={meta['total_cache_mb']}"
                ),
            }
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    if mode == "b2-topup-cod":
        meta = b2_topup_cod.remote()
        (ARTIFACTS_LOCAL / "teacher_cod_topup_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _append_ledger(
            {
                "ts_utc": meta["timestamp_utc"],
                "phase": "phase2_b2_topup_cod",
                "gpu": "H200",
                "rate_usd_h": meta["rate_usd_h"],
                "wall_s": meta["container_wall_s"],
                "est_usd": meta["est_usd"],
                "status": "ok",
                "notes": f"cod_total={meta['new_total_examples']}({meta['new_total_assistant_tokens']}tok), pt_mb={meta['pt_size_mb']}",
            }
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    if mode == "b3-train-loras":
        meta = b3_train_loras.remote()
        (ARTIFACTS_LOCAL / "train_pilot_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _append_ledger(
            {
                "ts_utc": meta["timestamp_utc"],
                "phase": "phase2_b3_train_loras",
                "gpu": "L40S",
                "rate_usd_h": meta["rate_usd_h"],
                "wall_s": meta["container_wall_s"],
                "est_usd": meta["est_usd"],
                "status": "ok",
                "notes": f"trained={list(meta['runs'].keys())}",
            }
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    if mode in ("b4-eval-ab", "b4-eval-composite"):
        phase = "ab" if mode == "b4-eval-ab" else "composite"
        meta, gz_map = b4_eval_multi_lora.remote(
            phase=phase, fin_winner=fin_winner, cod_winner=cod_winner, batch_size=batch_size
        )
        for name, gz_bytes in gz_map.items():
            raw_bytes = gzip.decompress(gz_bytes)
            if hashlib.sha256(raw_bytes).hexdigest() != meta["evals"][name]["sha256"]:
                raise RuntimeError(f"SHA mismatch on {name}")
            (ARTIFACTS_LOCAL / f"gen_{name}.jsonl").write_bytes(raw_bytes)
        (ARTIFACTS_LOCAL / f"b4_eval_{phase}_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _append_ledger(
            {
                "ts_utc": meta["timestamp_utc"],
                "phase": f"phase2_b4_eval_{phase}",
                "gpu": "L4",
                "rate_usd_h": meta["rate_usd_h"],
                "wall_s": meta["container_wall_s"],
                "est_usd": meta["est_usd"],
                "status": "ok",
                "notes": f"evals={list(meta['evals'].keys())}",
            }
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    raise ValueError(f"Unknown mode={mode}")
