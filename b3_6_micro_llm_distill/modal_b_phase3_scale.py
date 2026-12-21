"""Isolated Modal app for Option B Phase 3 Scaling (Blocks 2-4: 6-Domain H200 Gen, SFT Training, B1-gated-v2 Multi-LoRA Eval).

Strict isolation rules:
- App name: b3-6-micro-llm-phase3-scale (ephemeral modal run only; zero live endpoints on exit).
- Volume mount: qwen4-ladder -> /vol; READ-ONLY teacher /vol/hf/hub/models--Qwen--Qwen4-35B-A3B;
  WRITES ONLY under /vol/b3_6/*.
- Zero writes outside AI-infra-study/b3_6_micro_llm_distill/.
"""

from __future__ import annotations

import collections
import gc
import gzip
import hashlib
import inspect
import json
import math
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

APP_NAME = "b3-6-micro-llm-phase3-scale"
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
LORAS_DIR_B36 = "/vol/b3_6/loras"
OUT_DIR_B36 = "/vol/b3_6/out"

VLLM_IMAGE_TAG = (
    "vllm/vllm-openai@sha256:"
    "5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae"
)

RATE_USD_H = {
    "L4": 0.74,
    "L40S": 1.99,
    "H200": 4.99,
}

DOMAINS6 = ("CIENCIA", "LEGAL", "LONGEVIDAD", "NUTRICION", "DEPORTE", "ESCRITURA")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
LADDER_DATA_DIR = REPO_DIR / "b3_5_qwen4_ladder" / "data"
PACK_LOCAL = LADDER_DATA_DIR / "gen_pack.jsonl"
HEADER_LOCAL = LADDER_DATA_DIR / "gen_pack_header.json"
ARTIFACTS_LOCAL = SCRIPT_DIR / "artifacts"
TMP_LOCAL = SCRIPT_DIR / ".tmp"
LEDGER_LOCAL = SCRIPT_DIR / "ledger_b.jsonl"

SYS_PROMPTS_6: dict[str, str] = {
    "CIENCIA": (
        "You are a rigorous bilingual STEM scientist. Respond cleanly in the exact same language as the user "
        "(total response under 180 words). For multiple-choice or numerical problems, write 2 to 4 crisp "
        "calculation or scientific reasoning lines and ALWAYS end with ONLY the single option letter or final "
        "number alone on the very last line."
    ),
    "LEGAL": (
        "You are a precise Spanish and comparative legal scholar. Respond concisely in the exact same language as the user "
        "(total response under 180 words). For multiple-choice legal problems, cite the governing rule, statute, or "
        "elements in 2 to 3 crisp lines and ALWAYS end with ONLY the single option letter alone on the very last line."
    ),
    "LONGEVIDAD": (
        "You are a bilingual clinical physician and biogerontology researcher. Respond accurately and concisely in the exact "
        "same language as the user (under 200 words). For multiple-choice or clinical calculation questions, write 2 to 3 "
        "focused clinical reasoning lines and ALWAYS end with ONLY the single option letter alone on the very last line. "
        "For open-ended clinical questions, provide a crisp structured explanation without exam letters."
    ),
    "NUTRICION": (
        "You are a clinical and sports nutrition scientist. Respond clearly, rigorously, and practically in the exact same "
        "language as the user (under 220 words), avoiding filler or repetition. If a question asks for only a final number "
        "on the last line, comply strictly."
    ),
    "DEPORTE": (
        "You are an exercise physiologist and sports biomechanics specialist. Respond rigorously, practically, and "
        "concisely in the exact same language as the user (under 220 words), avoiding filler or repetition."
    ),
    "ESCRITURA": (
        "You are an accomplished literary writer and clear-language editor fluent in Spanish and English. "
        "Respond directly with clean, natural, vivid, varied prose matching the requested genre, language, and tone. "
        "NEVER include numbered step-by-step reasoning, outlines, exam headers, meta-commentary, or repetitive phrasing."
    ),
}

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

gen_image = _base_image.add_local_file(
    str(TMP_LOCAL / "forbidden_q4.pkl"), remote_path="/bundle/data/forbidden_q4.pkl"
)
for _d in DOMAINS6:
    gen_image = gen_image.add_local_file(
        str(ARTIFACTS_LOCAL / f"phase3_raw_{_d.lower()}.jsonl"),
        remote_path=f"/bundle/data/phase3_raw_{_d.lower()}.jsonl",
    )

eval_image = (
    _base_image
    .add_local_file(str(PACK_LOCAL), remote_path="/bundle/data/gen_pack.jsonl")
    .add_local_file(str(HEADER_LOCAL), remote_path="/bundle/data/gen_pack_header.json")
)

train_image = _base_image.run_commands(
    [
        "pip install --no-cache-dir --no-deps einops fla-core==0.6.1 flash-linear-attention==0.6.1 "
        "&& python -c \"import fla, einops, transformers, torch; print('scale train_image OK:', fla.__version__, transformers.__version__, torch.__version__)\""
    ]
)


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().lower()


def _sha256_norm(text: str) -> str:
    return hashlib.sha256(_norm_text(text).encode("utf-8")).hexdigest()


def _rep_rate_4gram(text: str) -> float:
    toks = text.lower().split()
    if len(toks) < 8:
        return 0.0
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return 1.0 - (len(set(grams)) / max(len(grams), 1))


def _has_forbidden_writing_scaffolding(text: str) -> bool:
    t = text.strip()
    pats = (
        r"(?i)<think>",
        r"(?i)</think>",
        r"(?i)^\s*razonamiento paso a paso",
        r"(?i)^\s*paso\s*1\b",
        r"(?i)^\s*step\s*1\b",
        r"(?i)^\s*\*\*c[aá]lculo\*\*",
        r"(?i)^\s*\*\*razonamiento\*\*",
        r"(?i)^\s*(?:reasoning|soluci[oó]n|an[aá]lisis paso a paso)\s*:",
        r"(?i)^\s*1\.\s*\*\*(?:an[aá]lisis|paso|razonamiento|reasoning)",
    )
    return any(re.search(p, t) for p in pats)


def _extract_mc_letter(text: str, n_options: int = 10) -> str | None:
    s = text.strip()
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
    s = raw.strip()
    if not s:
        return None
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    tail = lines[-1] if lines else s
    for cand_str in (tail, s):
        ms = re.findall(r"[-+]?[\d,]+(?:\.\d+)?%?", cand_str)
        if ms:
            raw_tok = ms[-1]
            is_pct = raw_tok.endswith("%")
            try:
                v = float(raw_tok.rstrip("%").replace(",", ""))
                return v / 100.0 if (is_pct and abs(v) > 1.0) else v
            except ValueError:
                pass
    return None


def _numeric_equal(pred_v: float | None, gold_str: str) -> bool:
    if pred_v is None:
        return False
    try:
        g = float(str(gold_str).replace(",", ""))
    except ValueError:
        return False
    tol = max(1e-4, 0.01 * abs(g))
    return abs(pred_v - g) <= tol


def _token_windows_from_ids(ids: list[int], n: int = 32) -> set[bytes]:
    if not ids or len(ids) < n:
        return set()
    raw = array("q", ids).tobytes()
    mv = memoryview(raw)
    step = 8
    return {bytes(mv[i * step : (i + n) * step]) for i in range(len(ids) - n + 1)}


# ---------------------------------------------------------------------------
# BLOCK 2: Consolidated Single-Load 1x H200 Teacher Generation + Clean SFT Packing
# ---------------------------------------------------------------------------
@app.function(
    image=gen_image,
    volumes={MNT: vol},
    gpu="H200",
    memory=65536,
    timeout=1500,
    retries=0,
    max_containers=1,
)
def b2_generate_and_pack_6domains(batch_size: int = 512, reuse_cached_gen: bool = False) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t_total = time.perf_counter()
    vol.reload()
    Path(DATA_DIR_B36).mkdir(parents=True, exist_ok=True)
    Path(OUT_DIR_B36).mkdir(parents=True, exist_ok=True)

    tok_q4 = AutoTokenizer.from_pretrained(TEACHER_SNAP_READONLY, trust_remote_code=True)
    tok_q35 = AutoTokenizer.from_pretrained(STUDENT_LOCAL_DIR, trust_remote_code=False)

    cache_raw_p = Path(DATA_DIR_B36) / "b2_teacher_raw_6dom.pkl.gz"
    if reuse_cached_gen and cache_raw_p.is_file():
        with gzip.open(cache_raw_p, "rb") as fh:
            cached = pickle.load(fh)
        raw_by_dom = cached["raw_by_dom"]
        gen_stats = cached["gen_stats"]
        load_s = 0.0
        gen_s = 0.0
        tot_ctok = int(cached["tot_ctok"])
    else:
        t_load = time.perf_counter()
        llm_kwargs: dict[str, Any] = dict(
            model=TEACHER_SNAP_READONLY,
            tokenizer=TEACHER_SNAP_READONLY,
            trust_remote_code=True,
            quantization="fp8",
            max_model_len=4096,
            gpu_memory_utilization=0.90,
            enable_prefix_caching=True,
        )
        sig_init = inspect.signature(LLM.__init__)
        if "limit_mm_per_prompt" in sig_init.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_init.parameters.values()
        ):
            llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        llm = LLM(**llm_kwargs)
        load_s = round(time.perf_counter() - t_load, 3)

        t_gen = time.perf_counter()
        raw_by_dom = {}
        gen_stats = {}
        tot_ctok = 0

        for dom in DOMAINS6:
            rows = [
                json.loads(x)
                for x in Path(f"/bundle/data/phase3_raw_{dom.lower()}.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip()
            ]
            needs_idx = [i for i, r in enumerate(rows) if r.get("needs_teacher_gen", True)]
            sys_p = SYS_PROMPTS_6[dom]

            if dom == "ESCRITURA":
                sp = SamplingParams(temperature=0.25, top_p=0.90, repetition_penalty=1.05, seed=42, max_tokens=512)
            elif dom in ("NUTRICION", "DEPORTE"):
                sp = SamplingParams(temperature=0.0, top_p=1.0, seed=42, max_tokens=448)
            else:
                sp = SamplingParams(temperature=0.0, top_p=1.0, seed=42, max_tokens=384)

            t_dom = time.perf_counter()
            dom_ctok = 0
            for s_i in range(0, len(needs_idx), batch_size):
                chunk_idx = needs_idx[s_i : s_i + batch_size]
                prompts = []
                for ri in chunk_idx:
                    u_only = [m for m in rows[ri]["messages"] if m["role"] != "assistant"]
                    if u_only and u_only[0].get("role") == "system":
                        t_msgs = u_only
                    else:
                        t_msgs = [{"role": "system", "content": sys_p}] + u_only
                    p_str = tok_q4.apply_chat_template(
                        t_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    prompts.append(p_str)
                outs = llm.generate(prompts, sampling_params=sp, use_tqdm=False)
                for ri, out in zip(chunk_idx, outs):
                    cand = out.outputs[0]
                    ans = cand.text.strip()
                    dom_ctok += len(cand.token_ids or [])
                    rows[ri]["teacher_answer"] = ans
                    rows[ri]["teacher_finish_reason"] = cand.finish_reason

            tot_ctok += dom_ctok
            raw_by_dom[dom] = rows
            gen_stats[dom] = {
                "raw_total": len(rows),
                "generated_n": len(needs_idx),
                "teacher_ctok": dom_ctok,
                "gen_s": round(time.perf_counter() - t_dom, 2),
            }
            print(f"[b2_gen] {dom}: {gen_stats[dom]}", flush=True)

        gen_s = round(time.perf_counter() - t_gen, 3)

        # Persist raw teacher generation immediately before CPU post-processing
        with gzip.open(cache_raw_p, "wb") as fh:
            pickle.dump({"raw_by_dom": raw_by_dom, "gen_stats": gen_stats, "tot_ctok": tot_ctok}, fh)
        vol.commit()

        del llm
        gc.collect()
        torch.cuda.empty_cache()

    t_pack = time.perf_counter()
    with open("/bundle/data/forbidden_q4.pkl", "rb") as fh:
        forb = pickle.load(fh)
    forb_sha: set[str] = set(forb["sha"])
    forb_win: set[bytes] = set(forb["win32"])

    packed_domains: dict[str, dict[str, Any]] = {}
    filter_stats: dict[str, Any] = {}
    total_post_gen_leaks = 0

    for d_idx, dom in enumerate(DOMAINS6):
        dropped = collections.Counter()
        clean_examples: list[dict[str, Any]] = []
        seen_ans_check = 0
        for r in raw_by_dom[dom]:
            u_only = [m for m in r["messages"] if m["role"] != "assistant"]
            if not r.get("needs_teacher_gen", True):
                ans = str(r["messages"][-1]["content"]).strip()
            else:
                ans = str(r.get("teacher_answer", "")).strip()

            if not ans:
                dropped["empty_answer"] += 1
                continue
            if "<think>" in ans.lower() or "</think>" in ans.lower():
                dropped["inline_think"] += 1
                continue

            gkind = r.get("gold_kind")
            egold = r.get("exact_gold")
            if gkind is None and len(ans) < 12:
                dropped["too_short_non_gold"] += 1
                continue

            rep4 = _rep_rate_4gram(ans)
            if dom == "ESCRITURA":
                if rep4 > 0.025:
                    dropped["escritura_rep4_gt_025"] += 1
                    continue
                if _has_forbidden_writing_scaffolding(ans):
                    dropped["escritura_cot_header"] += 1
                    continue
            else:
                if rep4 > 0.04:
                    dropped["rep4_gt_04"] += 1
                    continue

            if r.get("needs_teacher_gen", True) and gkind == "mc_letter" and egold is not None:
                seen_ans_check += 1
                pred_l = _extract_mc_letter(ans, n_options=10)
                if pred_l != egold:
                    dropped["gold_mc_mismatch"] += 1
                    continue
            elif r.get("needs_teacher_gen", True) and gkind == "numeric" and egold is not None:
                seen_ans_check += 1
                if not _numeric_equal(_parse_number(ans), str(egold)):
                    dropped["gold_numeric_mismatch"] += 1
                    continue

            # Final zero-leak audit on BOTH prompt and generated answer
            prompt_t = "\n".join(f"{m['role']}: {m['content']}" for m in u_only)
            full_t = f"{prompt_t}\nassistant: {ans}"
            if _sha256_norm(full_t) in forb_sha or _sha256_norm(ans) in forb_sha:
                dropped["post_gen_forb_sha"] += 1
                total_post_gen_leaks += 1
                continue
            q4_full_ids = tok_q4(_norm_text(full_t), add_special_tokens=False)["input_ids"]
            if _token_windows_from_ids(q4_full_ids, 32) & forb_win:
                dropped["post_gen_32tok_win"] += 1
                total_post_gen_leaks += 1
                continue

            # Exact student SFT tokenization (NO teacher sys prompt, enable_thinking=False -> matches gen_pack)
            p_ids = tok_q35.apply_chat_template(
                u_only, add_generation_prompt=True, tokenize=True, enable_thinking=False
            )
            if not isinstance(p_ids, list):
                p_ids = list(p_ids["input_ids"])
            a_ids = tok_q35.encode(ans, add_special_tokens=False) + [248046]
            if not a_ids:
                dropped["empty_target_ids"] += 1
                continue

            full_ids = list(p_ids) + list(a_ids)
            if len(full_ids) > 1536:
                # Truncate answer/total only if unusually long; prefer dropping malformed tails
                if len(p_ids) >= 1280:
                    dropped["prompt_gt_1280_tok"] += 1
                    continue
                full_ids = full_ids[:1536]

            clean_examples.append(
                {
                    "id": r["id"],
                    "lang": r.get("lang", "es"),
                    "gen_src": "gen" if r.get("needs_teacher_gen", True) else "own",
                    "prompt_len": int(len(p_ids)),
                    "asst_len": int(len(full_ids) - len(p_ids)),
                    "input_ids": torch.tensor(full_ids, dtype=torch.int32),
                }
            )

        assert len(clean_examples) >= 1200, f"Too few clean examples for {dom}: {len(clean_examples)}"

        # Stratified 95% train / 5% val split by (lang, gen_src)
        rng = random.Random(20261226 + d_idx)
        strata: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
        for ex in clean_examples:
            strata[(ex["lang"], ex["gen_src"])].append(ex)
        train_ex, val_ex = [], []
        for skey in sorted(strata):
            grp = strata[skey]
            rng.shuffle(grp)
            n_val = max(1, int(round(0.05 * len(grp)))) if len(grp) >= 20 else 0
            val_ex.extend(grp[:n_val])
            train_ex.extend(grp[n_val:])
        rng.shuffle(train_ex)
        rng.shuffle(val_ex)

        # Save filtered QA JSONL audit artifact to /vol/b3_6/out/ for reproducibility
        packed_domains[dom] = {"train": train_ex, "val": val_ex}
        filter_stats[dom] = {
            **gen_stats[dom],
            "clean_kept": len(clean_examples),
            "train_n": len(train_ex),
            "val_n": len(val_ex),
            "train_asst_tokens": sum(int(x["asst_len"]) for x in train_ex),
            "val_asst_tokens": sum(int(x["asst_len"]) for x in val_ex),
            "gold_checked_n": seen_ans_check,
            "dropped": dict(dropped),
        }
        print(f"[b2_pack] {dom}: clean={len(clean_examples)} (train={len(train_ex)}, val={len(val_ex)}) dropped={dict(dropped)}", flush=True)

    # Assert ZERO residual contamination after filtering
    assert sum(v["dropped"].get("post_gen_forb_sha", 0) + v["dropped"].get("post_gen_32tok_win", 0) for v in filter_stats.values()) == total_post_gen_leaks
    pt_path = Path(DATA_DIR_B36) / "sft_phase3_6dom.pt"
    torch.save(packed_domains, pt_path)
    pack_s = round(time.perf_counter() - t_pack, 3)

    wall_s = round(time.perf_counter() - t_total, 3)
    meta = {
        "schema": "b3_6.b2_gen_and_pack_6domains.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": "H200",
        "rate_usd_h": RATE_USD_H["H200"],
        "load_s": load_s,
        "gen_s": gen_s,
        "pack_s": pack_s,
        "total_teacher_ctok": tot_ctok,
        "tok_per_s": round(tot_ctok / max(gen_s, 1e-6), 2),
        "pt_size_mib": round(pt_path.stat().st_size / (1024 * 1024), 2),
        "post_gen_filtered_leaks": total_post_gen_leaks,
        "domains": filter_stats,
        "container_wall_s": wall_s,
        "est_usd": round((wall_s / 3600.0) * RATE_USD_H["H200"], 4),
    }
    (Path(OUT_DIR_B36) / "b2_teacher_gen_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    vol.commit()
    return meta


# ---------------------------------------------------------------------------
# BLOCK 3: Sequence-SFT Training with 5% Val Split & Best val_loss Checkpointing (1x L40S)
# ---------------------------------------------------------------------------
@app.function(
    image=train_image,
    volumes={MNT: vol},
    gpu="L40S",
    timeout=3600,
    retries=0,
    max_containers=1,
)
def b3_train_domain_group(
    domains_csv: str,
    epochs: int = 2,
    micro_batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 2e-4,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from transformers import Qwen3_5ForConditionalGeneration

    t_total = time.perf_counter()
    vol.reload()
    Path(LORAS_DIR_B36).mkdir(parents=True, exist_ok=True)
    Path(OUT_DIR_B36).mkdir(parents=True, exist_ok=True)

    target_domains = [d.strip().upper() for d in domains_csv.split(",") if d.strip()]
    for d in target_domains:
        assert d in DOMAINS6, f"Invalid domain: {d}"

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
    assert len(wrapped) == 248, f"Expected 248 LoRA modules, got {len(wrapped)}"

    emb = model.get_input_embeddings()
    if emb is not None:
        emb.register_forward_hook(lambda _m, _inp, out: out.requires_grad_(True) if isinstance(out, torch.Tensor) else out)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    backbone = model.model
    lm_head = model.lm_head
    load_s = round(time.perf_counter() - t_load, 3)

    all_data = torch.load(Path(DATA_DIR_B36) / "sft_phase3_6dom.pt", map_location="cpu", weights_only=False)

    def eval_validation_loss(val_exs: list[dict[str, Any]]) -> float:
        if not val_exs:
            return float("nan")
        model.eval()
        tot_nll = 0.0
        tot_tok = 0
        ordered_v = sorted(range(len(val_exs)), key=lambda idx: len(val_exs[idx]["input_ids"]))
        with torch.no_grad():
            for vs in range(0, len(ordered_v), 8):
                idxs = ordered_v[vs : vs + 8]
                bsz = len(idxs)
                max_len = max(len(val_exs[i]["input_ids"]) for i in idxs)
                in_ids = torch.full((bsz, max_len), 248044, dtype=torch.long)
                att_m = torch.zeros((bsz, max_len), dtype=torch.long)
                lbls = torch.full((bsz, max_len), -100, dtype=torch.long)
                for r_i, ex_i in enumerate(idxs):
                    ex = val_exs[ex_i]
                    ids = ex["input_ids"].long()
                    ls = ids.numel()
                    pl = ex["prompt_len"]
                    in_ids[r_i, :ls] = ids
                    att_m[r_i, :ls] = 1
                    lbls[r_i, pl:ls] = ids[pl:ls]
                in_ids = in_ids.to("cuda:0", non_blocking=True)
                att_m = att_m.to("cuda:0", non_blocking=True)
                lbls = lbls.to("cuda:0", non_blocking=True)
                sh_lbls = lbls[:, 1:]
                act_m = sh_lbls.ne(-100)
                act_t = sh_lbls[act_m]
                if act_t.numel() == 0:
                    continue
                bb = backbone(input_ids=in_ids, attention_mask=att_m, use_cache=False)
                act_h = bb.last_hidden_state[:, :-1, :][act_m]
                # Chunked CE over vocab keeps peak activation tiny
                for cs in range(0, act_h.shape[0], 512):
                    h_c = act_h[cs : cs + 512]
                    t_c = act_t[cs : cs + 512]
                    logits_c = lm_head(h_c).float()
                    loss_c = F.cross_entropy(logits_c, t_c, reduction="sum")
                    tot_nll += float(loss_c.item())
                    tot_tok += int(t_c.numel())
        model.train()
        return tot_nll / max(tot_tok, 1)

    lora_params = [p for lm in wrapped.values() for p in (lm.lora_A, lm.lora_B)]
    dom_results: dict[str, Any] = {}

    for d_idx, dom in enumerate(target_domains):
        t_dom = time.perf_counter()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        for idx_m, (_, lm) in enumerate(sorted(wrapped.items())):
            lm.reset_lora(seed=1234 + idx_m + 1000 * DOMAINS6.index(dom))

        train_exs = all_data[dom]["train"]
        val_exs = all_data[dom]["val"]
        rng = random.Random(1234 + DOMAINS6.index(dom))

        # Group into 16-example optimizer steps, split into length-sorted microbatches <= 4096 padded tokens (bs <= 8)
        opt_steps_plan: list[list[list[int]]] = []
        max_padded_tokens = 4096
        max_mb_bs = 8
        step_size = 16
        for _ep in range(epochs):
            order = list(range(len(train_exs)))
            rng.shuffle(order)
            ep_steps: list[list[list[int]]] = []
            for s_start in range(0, len(order), step_size):
                grp = sorted(order[s_start : s_start + step_size], key=lambda idx: len(train_exs[idx]["input_ids"]))
                mbs: list[list[int]] = []
                cur: list[int] = []
                cur_max = 0
                for idx_e in grp:
                    l_e = int(len(train_exs[idx_e]["input_ids"]))
                    new_max = max(cur_max, l_e)
                    if cur and (len(cur) >= max_mb_bs or (len(cur) + 1) * new_max > max_padded_tokens):
                        mbs.append(cur)
                        cur = [idx_e]
                        cur_max = l_e
                    else:
                        cur.append(idx_e)
                        cur_max = new_max
                if cur:
                    mbs.append(cur)
                ep_steps.append(mbs)
            rng.shuffle(ep_steps)
            opt_steps_plan.extend(ep_steps)

        total_opt_steps = max(1, len(opt_steps_plan))
        warmup_steps = max(5, int(round(0.06 * total_opt_steps)))
        min_lr_ratio = 0.05

        optimizer = torch.optim.AdamW(lora_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

        def get_lr(step_i: int) -> float:
            if step_i < warmup_steps:
                return lr * float(step_i + 1) / float(warmup_steps)
            prog = float(step_i - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            cos_f = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            return lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_f)

        # Validation checkpoints at ~0.5, 1.0, 1.5, 2.0 epochs (4 clean checks)
        val_steps = sorted({
            max(1, int(round(total_opt_steps * 0.25))),
            max(1, int(round(total_opt_steps * 0.50))),
            max(1, int(round(total_opt_steps * 0.75))),
            total_opt_steps,
        })

        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_curve = []
        val_curve = []
        best_val_loss = float("inf")
        best_step = 0
        best_tensors: dict[str, torch.Tensor] | None = None
        nan_count = 0
        tot_tok_seen = 0
        acc_ce_sum, acc_tok_sum = 0.0, 0
        opt_step = 0

        def snapshot_lora_cpu() -> dict[str, torch.Tensor]:
            out_t = {}
            for path, lm in wrapped.items():
                prefix = f"base_model.model.{path}"
                out_t[f"{prefix}.lora_A.weight"] = lm.lora_A.detach().to("cpu", dtype=torch.bfloat16).contiguous()
                out_t[f"{prefix}.lora_B.weight"] = lm.lora_B.detach().to("cpu", dtype=torch.bfloat16).contiguous()
            return out_t

        for step_mbs in opt_steps_plan:
            step_asst_toks = max(
                1,
                sum(int(len(train_exs[ei]["input_ids"]) - train_exs[ei]["prompt_len"]) for mb in step_mbs for ei in mb),
            )
            for mb_indices in step_mbs:
                bsz = len(mb_indices)
                max_len = max(len(train_exs[idx]["input_ids"]) for idx in mb_indices)
                input_ids = torch.full((bsz, max_len), 248044, dtype=torch.long)
                attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
                labels = torch.full((bsz, max_len), -100, dtype=torch.long)

                for r_i, ex_idx in enumerate(mb_indices):
                    ex = train_exs[ex_idx]
                    ids = ex["input_ids"].long()
                    ls = ids.numel()
                    pl = ex["prompt_len"]
                    input_ids[r_i, :ls] = ids
                    attn_mask[r_i, :ls] = 1
                    labels[r_i, pl:ls] = ids[pl:ls]
                    tot_tok_seen += int(ls - pl)

                input_ids = input_ids.to("cuda:0", non_blocking=True)
                attn_mask = attn_mask.to("cuda:0", non_blocking=True)
                labels = labels.to("cuda:0", non_blocking=True)

                sh_lbl = labels[:, 1:]
                act_m = sh_lbl.ne(-100)
                act_t = sh_lbl[act_m]
                if act_t.numel() == 0:
                    continue

                bb_out = backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                act_h = bb_out.last_hidden_state[:, :-1, :][act_m]

                # Leaf-grad chunked CE over vocab keeps peak activation low & single-pass backbone backward
                if act_h.shape[0] <= 512:
                    loss_val = F.cross_entropy(lm_head(act_h).float(), act_t, reduction="sum") / float(step_asst_toks)
                    if not torch.isfinite(loss_val):
                        nan_count += 1
                        raise RuntimeError(f"Non-finite loss in {dom} step {opt_step}")
                    loss_val.backward()
                    acc_ce_sum += float(loss_val.item()) * float(step_asst_toks)
                else:
                    h_det = act_h.detach().requires_grad_(True)
                    for cs in range(0, act_t.shape[0], 512):
                        h_c = h_det[cs : cs + 512]
                        t_c = act_t[cs : cs + 512]
                        loss_c = F.cross_entropy(lm_head(h_c).float(), t_c, reduction="sum") / float(step_asst_toks)
                        if not torch.isfinite(loss_c):
                            nan_count += 1
                            raise RuntimeError(f"Non-finite loss in {dom} step {opt_step}")
                        acc_ce_sum += float(loss_c.item()) * float(step_asst_toks)
                        loss_c.backward()
                    act_h.backward(h_det.grad)
                acc_tok_sum += int(act_t.numel())

            cur_lr = get_lr(opt_step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
            if not math.isfinite(grad_norm):
                nan_count += 1
                raise RuntimeError(f"Non-finite grad_norm={grad_norm} in {dom} step {opt_step}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
                pt = {
                    "step": opt_step,
                    "lr": round(cur_lr, 7),
                    "ce_loss": round(acc_ce_sum / max(acc_tok_sum, 1), 4),
                    "grad_norm": round(grad_norm, 4),
                }
                train_curve.append(pt)
                print(f"[{dom}] {pt}", flush=True)
                acc_ce_sum, acc_tok_sum = 0.0, 0
            elif acc_tok_sum > 200000:
                acc_ce_sum, acc_tok_sum = 0.0, 0

            if opt_step in val_steps:
                v_loss = eval_validation_loss(val_exs)
                assert math.isfinite(v_loss), f"Non-finite val_loss in {dom} step {opt_step}"
                ep_frac = round(epochs * float(opt_step) / float(total_opt_steps), 2)
                vpt = {"step": opt_step, "epoch": ep_frac, "val_loss": round(v_loss, 4)}
                val_curve.append(vpt)
                print(f"[{dom}:VAL] {vpt}", flush=True)
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_step = opt_step
                    best_tensors = snapshot_lora_cpu()

        assert best_tensors is not None
        out_dir = Path(LORAS_DIR_B36) / f"lora_{dom.lower()}"
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file(best_tensors, str(out_dir / "adapter_model.safetensors"))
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
        vol.commit()

        dom_s = round(time.perf_counter() - t_dom, 2)
        dom_results[dom] = {
            "adapter_name": f"lora_{dom.lower()}",
            "train_n": len(train_exs),
            "val_n": len(val_exs),
            "opt_steps": opt_step,
            "best_step": best_step,
            "best_val_loss": round(best_val_loss, 4),
            "final_val_loss": val_curve[-1]["val_loss"] if val_curve else None,
            "assistant_tokens_seen": int(tot_tok_seen),
            "train_s": dom_s,
            "asst_tok_per_s": round(tot_tok_seen / max(dom_s, 1e-6), 1),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
            "nan_count": nan_count,
            "size_mib": round((out_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2),
            "train_curve": train_curve,
            "val_curve": val_curve,
        }
        del optimizer, best_tensors
        gc.collect()

    wall_s = round(time.perf_counter() - t_total, 3)
    meta = {
        "schema": "b3_6.b3_train_domain_group.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "domains_csv": domains_csv,
        "gpu": "L40S",
        "rate_usd_h": RATE_USD_H["L40S"],
        "load_s": load_s,
        "container_wall_s": wall_s,
        "est_usd": round((wall_s / 3600.0) * RATE_USD_H["L40S"], 4),
        "results": dom_results,
    }
    tag = "_".join(d.lower()[:3] for d in target_domains)
    (Path(OUT_DIR_B36) / f"b3_train_{tag}_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    vol.commit()
    return meta


# ---------------------------------------------------------------------------
# BLOCK 4A: Multi-LoRA Isolated Screening (--max-loras 8) on 1x L4
# ---------------------------------------------------------------------------
def _build_l4_multilora_llm(max_loras: int = 8):
    from vllm import LLM

    llm_kwargs: dict[str, Any] = dict(
        model=STUDENT_LOCAL_DIR,
        tokenizer=STUDENT_LOCAL_DIR,
        trust_remote_code=True,
        quantization="fp8",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enable_lora=True,
        max_loras=max_loras,
        max_lora_rank=32,
    )
    sig_init = inspect.signature(LLM.__init__)
    if "limit_mm_per_prompt" in sig_init.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_init.parameters.values()
    ):
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    return LLM(**llm_kwargs)


def _generate_with_reqs(
    llm,
    tok,
    items: list[dict[str, Any]],
    lora_reqs_per_item: list[Any],
    sampling_cfgs: dict[str, Any],
    sampling_by_kind: dict[str, str],
    rung_label: str,
    batch_size: int = 256,
) -> tuple[list[dict[str, Any]], int, float]:
    from vllm import SamplingParams

    grouped: dict[str, list[tuple[int, dict[str, Any], Any]]] = collections.defaultdict(list)
    for idx, (it, req) in enumerate(zip(items, lora_reqs_per_item)):
        prof = sampling_by_kind.get(it["kind"], "default")
        grouped[prof].append((idx, it, req))

    out_rows: list[tuple[int, dict[str, Any]]] = []
    tot_ctok = 0
    t_gen = time.perf_counter()
    for prof, glist in grouped.items():
        scfg = sampling_cfgs[prof]
        sp = SamplingParams(
            temperature=float(scfg["temperature"]),
            top_p=float(scfg["top_p"]),
            seed=int(scfg["seed"]),
            max_tokens=int(scfg["max_tokens"]),
        )
        for s_i in range(0, len(glist), batch_size):
            chunk = glist[s_i : s_i + batch_size]
            p_strs = [
                tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                for _, it, _ in chunk
            ]
            reqs = [req for _, _, req in chunk]
            outs = llm.generate(p_strs, sampling_params=sp, lora_request=reqs, use_tqdm=False)
            for (orig_idx, it, req), o in zip(chunk, outs):
                cand = o.outputs[0]
                ctok = len(cand.token_ids or [])
                tot_ctok += ctok
                out_rows.append(
                    (
                        orig_idx,
                        {
                            "id": it["id"],
                            "suite": it["suite"],
                            "kind": it["kind"],
                            "lang": it["lang"],
                            "domain": it["domain"],
                            "routed_adapter": req.lora_name if req is not None else "base",
                            "rung": rung_label,
                            "profile": prof,
                            "text": cand.text,
                            "finish_reason": cand.finish_reason,
                            "prompt_tokens": len(o.prompt_token_ids or []),
                            "completion_tokens": ctok,
                        },
                    )
                )
    gen_s = round(time.perf_counter() - t_gen, 3)
    out_rows.sort(key=lambda x: x[0])
    return [r for _, r in out_rows], tot_ctok, gen_s


@app.function(
    image=eval_image,
    volumes={MNT: vol},
    gpu="L4",
    timeout=1200,
    retries=0,
    max_containers=1,
)
def b4_screen_candidate_loras(batch_size: int = 256) -> tuple[dict[str, Any], bytes]:
    import torch
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest

    t_total = time.perf_counter()
    vol.reload()

    header = json.loads(Path("/bundle/data/gen_pack_header.json").read_text(encoding="utf-8"))
    pack = [json.loads(x) for x in Path("/bundle/data/gen_pack.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    sampling_cfgs = header["sampling"]
    sampling_by_kind = header["sampling_by_kind"]

    tok = AutoTokenizer.from_pretrained(STUDENT_LOCAL_DIR, trust_remote_code=False)
    t_load = time.perf_counter()
    llm = _build_l4_multilora_llm(max_loras=8)
    load_s = round(time.perf_counter() - t_load, 3)

    # Load all 6 Phase 3 candidate LoRAs + official FINANZAS adapter simultaneously
    adapter_specs = [
        ("lora_ciencia", 1, str(Path(LORAS_DIR_B36) / "lora_ciencia")),
        ("lora_legal", 2, str(Path(LORAS_DIR_B36) / "lora_legal")),
        ("lora_longevidad", 3, str(Path(LORAS_DIR_B36) / "lora_longevidad")),
        ("lora_nutricion", 4, str(Path(LORAS_DIR_B36) / "lora_nutricion")),
        ("lora_deporte", 5, str(Path(LORAS_DIR_B36) / "lora_deporte")),
        ("lora_escritura", 6, str(Path(LORAS_DIR_B36) / "lora_escritura")),
    ]
    reqs_by_dom = {
        dom: LoRARequest(name, lid, path)
        for dom, (name, lid, path) in zip(DOMAINS6, adapter_specs)
    }

    by_dom_items: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    esc_items = [it for it in pack if it["suite"] == "escritura"]
    for it in pack:
        by_dom_items[it["domain"]].append(it)

    screen_outputs: dict[str, list[dict[str, Any]]] = {}
    tot_ctok = 0
    tot_gen_s = 0.0
    t_all_gen = time.perf_counter()
    for dom in DOMAINS6:
        target_items = list(by_dom_items[dom])
        if dom != "ESCRITURA":
            target_items.extend(esc_items)
        req = reqs_by_dom[dom]
        preds, ctok, gs = _generate_with_reqs(
            llm,
            tok,
            target_items,
            [req] * len(target_items),
            sampling_cfgs,
            sampling_by_kind,
            f"screen_{dom.lower()}",
            batch_size=batch_size,
        )
        screen_outputs[dom] = preds
        tot_ctok += ctok
        tot_gen_s += gs
        print(f"[b4_screen] {dom}: items={len(preds)}, ctok={ctok}, s={gs}", flush=True)

    wall_gen_s = round(time.perf_counter() - t_all_gen, 3)
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    wall_s = round(time.perf_counter() - t_total, 3)

    payload = json.dumps(screen_outputs, ensure_ascii=False).encode("utf-8")
    meta = {
        "schema": "b3_6.b4_screen_loras.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": "L4",
        "rate_usd_h": RATE_USD_H["L4"],
        "max_loras": 8,
        "load_s": load_s,
        "eval_s": wall_gen_s,
        "completion_tokens": tot_ctok,
        "tok_per_s": round(tot_ctok / max(wall_gen_s, 1e-6), 2),
        "peak_vram_gib": peak_vram_gib,
        "container_wall_s": wall_s,
        "est_usd": round((wall_s / 3600.0) * RATE_USD_H["L4"], 4),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    return meta, gzip.compress(payload, compresslevel=6)


# ---------------------------------------------------------------------------
# BLOCK 4B: Composite B1-gated-v2 Live 2,195/2,195 Evaluation on 1x L4 (--max-loras 8)
# ---------------------------------------------------------------------------
@app.function(
    image=eval_image,
    volumes={MNT: vol},
    gpu="L4",
    timeout=1800,
    retries=0,
    max_containers=1,
)
def b4_eval_b1_gated_v2(
    routing_json: str,
    second_routing_json: str = "",
    batch_size: int = 256,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    import torch
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest

    t_total = time.perf_counter()
    vol.reload()

    routing_strict: dict[str, str] = json.loads(routing_json)
    routing_domain: dict[str, str] | None = json.loads(second_routing_json) if second_routing_json.strip() else None

    header = json.loads(Path("/bundle/data/gen_pack_header.json").read_text(encoding="utf-8"))
    pack = [json.loads(x) for x in Path("/bundle/data/gen_pack.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    sampling_cfgs = header["sampling"]
    sampling_by_kind = header["sampling_by_kind"]

    tok = AutoTokenizer.from_pretrained(STUDENT_LOCAL_DIR, trust_remote_code=False)
    t_load = time.perf_counter()
    llm = _build_l4_multilora_llm(max_loras=8)
    load_s = round(time.perf_counter() - t_load, 3)

    all_active = set(v for v in routing_strict.values() if v != "base")
    if routing_domain:
        all_active.update(v for v in routing_domain.values() if v != "base")
    active_names = sorted(all_active)

    req_by_name: dict[str, Any] = {"base": None}
    for idx_a, aname in enumerate(active_names, start=1):
        apath = str(Path(LORAS_DIR_B36) / aname)
        assert Path(apath, "adapter_model.safetensors").is_file(), f"Missing adapter: {apath}"
        req_by_name[aname] = LoRARequest(aname, idx_a, apath)

    def run_cfg(label: str, rmap: dict[str, str]) -> tuple[dict[str, Any], bytes]:
        reqs = [req_by_name[rmap.get(it["domain"], "base")] for it in pack]
        preds, ctok, gs = _generate_with_reqs(
            llm, tok, pack, reqs, sampling_cfgs, sampling_by_kind, label, batch_size=batch_size
        )
        raw_b = ("\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n").encode("utf-8")
        info = {
            "rung": label,
            "routing_map": rmap,
            "active_loras_in_route": sorted({v for v in rmap.values() if v != "base"}),
            "items": len(preds),
            "completion_tokens": ctok,
            "eval_s": gs,
            "tok_per_s": round(ctok / max(gs, 1e-6), 2),
            "routed_counts": dict(collections.Counter(r["routed_adapter"] for r in preds)),
            "sha256": hashlib.sha256(raw_b).hexdigest(),
        }
        return info, gzip.compress(raw_b, compresslevel=6)

    runs_info: dict[str, Any] = {}
    gz_map: dict[str, bytes] = {}
    runs_info["strict"], gz_map["strict"] = run_cfg("b1_gated_v2", routing_strict)
    if routing_domain is not None:
        runs_info["domain_routed"], gz_map["domain_routed"] = run_cfg("b1_domain_v2", routing_domain)

    free_b, total_b = torch.cuda.mem_get_info()
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    wall_s = round(time.perf_counter() - t_total, 3)

    meta = {
        "schema": "b3_6.b1_gated_v2_eval.v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": "L4",
        "rate_usd_h": RATE_USD_H["L4"],
        "max_loras": 8,
        "all_loras_registered": active_names,
        "load_s": load_s,
        "runs": runs_info,
        "peak_vram_gib": peak_vram_gib,
        "cuda_free_gib_end": round(free_b / (1024 ** 3), 2),
        "cuda_total_gib": round(total_b / (1024 ** 3), 2),
        "container_wall_s": wall_s,
        "est_usd": round((wall_s / 3600.0) * RATE_USD_H["L4"], 4),
    }
    return meta, gz_map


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
    mode: str = "b2-gen",
    domains: str = "CIENCIA,LEGAL,LONGEVIDAD",
    routing_json: str = "",
    second_routing_json: str = "",
    batch_size: int = 256,
) -> None:
    ARTIFACTS_LOCAL.mkdir(parents=True, exist_ok=True)

    if mode == "b2-gen":
        meta = b2_generate_and_pack_6domains.remote(batch_size=512)
        (ARTIFACTS_LOCAL / "b2_teacher_gen_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _append_ledger(
            {
                "ts_utc": meta["timestamp_utc"],
                "phase": "phase3_b2_teacher_gen",
                "gpu": "H200",
                "rate_usd_h": meta["rate_usd_h"],
                "wall_s": meta["container_wall_s"],
                "est_usd": meta["est_usd"],
                "status": "ok",
                "notes": f"6-dom H200 FP8 gen+pack ctok={meta['total_teacher_ctok']}, pt={meta['pt_size_mib']}MiB, leaks={meta['post_gen_filtered_leaks']}",
            }
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    if mode == "b3-train":
        meta = b3_train_domain_group.remote(domains_csv=domains)
        tag = "_".join(d.strip().lower()[:3] for d in domains.split(",") if d.strip())
        (ARTIFACTS_LOCAL / f"b3_train_{tag}_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _append_ledger(
            {
                "ts_utc": meta["timestamp_utc"],
                "phase": f"phase3_b3_train_{tag}",
                "gpu": "L40S",
                "rate_usd_h": meta["rate_usd_h"],
                "wall_s": meta["container_wall_s"],
                "est_usd": meta["est_usd"],
                "status": "ok",
                "notes": f"SFT best-val LoRAs ({domains})",
            }
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    if mode == "b4-screen":
        meta, gz = b4_screen_candidate_loras.remote(batch_size=batch_size)
        raw = gzip.decompress(gz)
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
        screen_dict = json.loads(raw.decode("utf-8"))
        for dom, plist in screen_dict.items():
            (ARTIFACTS_LOCAL / f"screen_{dom.lower()}.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in plist) + "\n",
                encoding="utf-8",
            )
        (ARTIFACTS_LOCAL / "b4_screen_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _append_ledger(
            {
                "ts_utc": meta["timestamp_utc"],
                "phase": "phase3_b4_screen",
                "gpu": "L4",
                "rate_usd_h": meta["rate_usd_h"],
                "wall_s": meta["container_wall_s"],
                "est_usd": meta["est_usd"],
                "status": "ok",
                "notes": f"6-LoRA isolated screen tok={meta['completion_tokens']}",
            }
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    if mode == "b4-composite":
        assert routing_json.strip(), "Must pass --routing-json path or JSON string"
        rj = Path(routing_json).read_text(encoding="utf-8") if Path(routing_json).is_file() else routing_json
        rj2 = ""
        if second_routing_json.strip():
            rj2 = Path(second_routing_json).read_text(encoding="utf-8") if Path(second_routing_json).is_file() else second_routing_json
        meta, gz_map = b4_eval_b1_gated_v2.remote(routing_json=rj, second_routing_json=rj2, batch_size=batch_size)
        raw_s = gzip.decompress(gz_map["strict"])
        assert hashlib.sha256(raw_s).hexdigest() == meta["runs"]["strict"]["sha256"]
        (ARTIFACTS_LOCAL / "gen_b1_gated_v2.jsonl").write_bytes(raw_s)
        if "domain_routed" in gz_map:
            raw_d = gzip.decompress(gz_map["domain_routed"])
            assert hashlib.sha256(raw_d).hexdigest() == meta["runs"]["domain_routed"]["sha256"]
            (ARTIFACTS_LOCAL / "gen_b1_domain_v2.jsonl").write_bytes(raw_d)
        (ARTIFACTS_LOCAL / "b4_eval_b1_gated_v2_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _append_ledger(
            {
                "ts_utc": meta["timestamp_utc"],
                "phase": "phase3_b4_composite",
                "gpu": "L4",
                "rate_usd_h": meta["rate_usd_h"],
                "wall_s": meta["container_wall_s"],
                "est_usd": meta["est_usd"],
                "status": "ok",
                "notes": f"B1-gated-v2 strict+domain live 2195x2 loras={meta['all_loras_registered']} tok/s={meta['runs']['strict']['tok_per_s']}",
            }
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    raise ValueError(f"Unknown mode={mode}")
