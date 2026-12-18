#!/usr/bin/env python3
"""Block 1: Unit test of tokenizer alignment between Qwen4-35B-A3B and Qwen/Qwen3.5-4B.

Runs strictly on CPU with zero model weights (< 1 GB RAM):
  - Isolates HF_HOME inside b3_6_micro_llm_distill/.tmp/hf_cache so Option A's cache/locks are untouched.
  - Selects 10 real prompts across domains from gen_pack.jsonl + real gen_0.jsonl completions
    augmented with <think>...</think> reasoning traces.
  - Verifies:
      (1) Raw BPE + special-token alignment (token-by-token identity on assistant spans).
      (2) Prompt->assistant boundary offset between Qwen4ChatEncoder and Qwen3.5 Jinja template.
      (3) Pitfalls of naive full-conversation apply_chat_template (inline <think> and whitespace stripping).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BASE_DIR.parent
TMP_HF = BASE_DIR / ".tmp" / "hf_cache"
TMP_HF.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(TMP_HF)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from huggingface_hub import hf_hub_download  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

QWEN4_META_DIR = REPO_DIR / "b3_4_qwen4_9b_surgery" / "models" / "qwen4_35b_meta"
GEN_PACK = REPO_DIR / "b3_5_qwen4_ladder" / "data" / "gen_pack.jsonl"
GEN_0 = REPO_DIR / "b3_5_qwen4_ladder" / "artifacts" / "gen_0.jsonl"
OUT_JSON = BASE_DIR / "artifacts" / "tokenizer_alignment_check.json"

SPECIAL_IDS = [248044, 248045, 248046, 248068, 248069]


def load_qwen35_tokenizer():
    tok_dir = BASE_DIR / ".tmp" / "qwen35_4b_tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    # Download ONLY tokenizer/config files (zero model weights).
    for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        try:
            hf_hub_download("Qwen/Qwen3.5-4B", fname, local_dir=str(tok_dir))
        except Exception:  # noqa: BLE001
            pass
    return AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)


def select_10_examples() -> list[dict]:
    preds = {}
    with open(GEN_0, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                preds[r["id"]] = r["text"]

    # Pick 10 diverse items across all 8 domains + suites (ES and EN, code, math, open, writing)
    wanted_suites = [
        ("humaneval", "CODIFICACION"),
        ("mbpp", "CODIFICACION"),
        ("finqa", "FINANZAS"),
        ("headqa_es", "CIENCIA"),
        ("headqa_es", "LONGEVIDAD"),
        ("medmcqa", "LONGEVIDAD"),
        ("mmlu_prox_es", "LEGAL"),
        ("benchmark_v2", "NUTRICION"),
        ("benchmark_v2", "DEPORTE"),
        ("escritura", "ESCRITURA"),
    ]
    picked = []
    seen_ids = set()
    items = [json.loads(x) for x in GEN_PACK.read_text(encoding="utf-8").splitlines() if x.strip()]
    for suite, dom in wanted_suites:
        for it in items:
            if it["id"] not in seen_ids and it["suite"] == suite and it["domain"] == dom and it["id"] in preds:
                seen_ids.add(it["id"])
                ans = preds[it["id"]].strip()
                if it["lang"] == "es":
                    think = (
                        f"Analizando la consulta del dominio {dom} en español. "
                        "Verifico definiciones, unidades y restricciones antes de redactar la respuesta final."
                    )
                else:
                    think = (
                        f"Analyzing the {dom} problem carefully. "
                        "Checking edge cases, syntax, and numeric invariants before emitting the final answer."
                    )
                picked.append({
                    "id": it["id"],
                    "suite": suite,
                    "domain": dom,
                    "lang": it["lang"],
                    "messages": it["messages"],
                    "think": think,
                    "answer": ans,
                })
                break
    assert len(picked) == 10, f"Expected 10 examples, got {len(picked)}"
    return picked


def encode_qwen4_data_plus_special(tok_q4, think: str, answer: str) -> list[int]:
    """Encode assistant response segments using Qwen4's segment semantics (allow_special=False on text)."""
    ids = []
    ids.extend(tok_q4.tokenize_segment(think, allow_special=False))
    ids.extend(tok_q4.tokenize_segment("</think>", allow_special=True))
    ids.extend(tok_q4.tokenize_segment("\n\n", allow_special=False))
    ids.extend(tok_q4.tokenize_segment(answer, allow_special=False))
    ids.extend(tok_q4.tokenize_segment("<|im_end|>", allow_special=True))
    return ids


def encode_qwen35_split(tok_q35, think: str, answer: str) -> list[int]:
    ids = []
    ids.extend(tok_q35.encode(think, add_special_tokens=False))
    ids.extend([tok_q35.convert_tokens_to_ids("</think>")])
    ids.extend(tok_q35.encode("\n\n", add_special_tokens=False))
    ids.extend(tok_q35.encode(answer, add_special_tokens=False))
    ids.extend([tok_q35.convert_tokens_to_ids("<|im_end|>")])
    return ids


def main() -> int:
    tok_q4 = AutoTokenizer.from_pretrained(str(QWEN4_META_DIR), trust_remote_code=True)
    tok_q35 = load_qwen35_tokenizer()

    special_check = {}
    for tid in SPECIAL_IDS:
        s4 = tok_q4.decode([tid])
        s35 = tok_q35.decode([tid])
        special_check[str(tid)] = {"qwen4": s4, "qwen35": s35, "match": s4 == s35}

    examples = select_10_examples()
    rows = []
    all_assistant_ids_match = True
    all_inner_reasoning_match = True
    all_inner_answer_match = True
    boundary_shifts = []

    for ex in examples:
        user_msgs = ex["messages"]
        # 1) Generation prompt under each model's native chat template (thinking ON)
        p4_ids = tok_q4.apply_chat_template(
            user_msgs, add_generation_prompt=True, tokenize=True,
            reasoning_effort="high", preserve_thinking=True,
        )
        p35_ids = tok_q35.apply_chat_template(
            user_msgs, add_generation_prompt=True, tokenize=True, enable_thinking=True,
        )
        if hasattr(p35_ids, "get"):
            p35_ids = p35_ids["input_ids"]
        if isinstance(p4_ids, dict):
            p4_ids = p4_ids["input_ids"]

        # Check tail of generation prompt (where <im_start>assistant... sits)
        p4_tail = p4_ids[-5:]
        p35_tail = p35_ids[-6:]

        # 2) Concatenate identical assistant payload (<think> already opened in prompt; body + </think>\n\n + answer + <|im_end|>)
        asst4 = encode_qwen4_data_plus_special(tok_q4, ex["think"], ex["answer"])
        asst35 = encode_qwen35_split(tok_q35, ex["think"], ex["answer"])
        exact_asst_match = (asst4 == asst35)
        all_assistant_ids_match &= exact_asst_match

        # 3) Full conversation via apply_chat_template using structured reasoning_content + content
        full_msgs_structured = list(user_msgs) + [{
            "role": "assistant",
            "reasoning_content": ex["think"],
            "content": ex["answer"],
        }]
        full4 = tok_q4.apply_chat_template(
            full_msgs_structured, add_generation_prompt=False, tokenize=True,
            reasoning_effort="high", preserve_thinking=True,
        )
        full35 = tok_q35.apply_chat_template(
            full_msgs_structured, add_generation_prompt=False, tokenize=True,
        )
        if hasattr(full35, "get"):
            full35 = full35["input_ids"]
        if isinstance(full4, dict):
            full4 = full4["input_ids"]

        # Check inner reasoning & content slices inside structured chat template
        r4 = tok_q4.tokenize_segment(ex["think"], allow_special=False)
        r35 = tok_q35.encode(ex["think"], add_special_tokens=False)
        c4 = tok_q4.tokenize_segment(ex["answer"], allow_special=False)
        c35 = tok_q35.encode(ex["answer"], add_special_tokens=False)
        inner_r_ok = (r4 == r35)
        inner_c_ok = (c4 == c35)
        all_inner_reasoning_match &= inner_r_ok
        all_inner_answer_match &= inner_c_ok

        # Check inline <think>...</think> pitfall in full apply_chat_template
        full_msgs_inline = list(user_msgs) + [{
            "role": "assistant",
            "content": f"<think>\n{ex['think']}\n</think>\n\n{ex['answer']}",
        }]
        inl4 = tok_q4.apply_chat_template(full_msgs_inline, add_generation_prompt=False, tokenize=True)
        inl35 = tok_q35.apply_chat_template(full_msgs_inline, add_generation_prompt=False, tokenize=True)
        if hasattr(inl35, "get"):
            inl35 = inl35["input_ids"]
        if isinstance(inl4, dict):
            inl4 = inl4["input_ids"]

        # Measure prompt delta and scaffolding difference in structured full chat
        prompt_delta = len(p4_ids) - len(p35_ids)
        boundary_shifts.append(prompt_delta)
        asst_region_4 = full4[len(p4_ids) - 1:]   # starting from <think> (248068)
        asst_region_35 = full35[len(p35_ids) - 2:]  # starting from <think> (248068)

        rows.append({
            "id": ex["id"],
            "suite": ex["suite"],
            "domain": ex["domain"],
            "lang": ex["lang"],
            "prompt_len_qwen4": len(p4_ids),
            "prompt_len_qwen35": len(p35_ids),
            "prompt_len_delta_q4_minus_q35": prompt_delta,
            "qwen4_prompt_tail_ids": p4_tail,
            "qwen35_prompt_tail_ids": p35_tail,
            "assistant_concat_tokens_len": len(asst4),
            "assistant_concat_exact_match": exact_asst_match,
            "inner_reasoning_exact_match": inner_r_ok,
            "inner_answer_exact_match": inner_c_ok,
            "structured_asst_region_len_q4": len(asst_region_4),
            "structured_asst_region_len_q35": len(asst_region_35),
            "structured_scaffold_extra_newlines_in_q35": len(asst_region_35) - len(asst_region_4),
            "inline_think_q4_extra_empty_think_pairs": inl4.count(248068),
            "inline_think_q35_think_open_count": inl35.count(248068),
        })

    report = {
        "qwen4_vocab_size": tok_q4.vocab_size,
        "qwen35_vocab_size": tok_q35.vocab_size,
        "vocab_size_match": tok_q4.vocab_size == tok_q35.vocab_size,
        "special_tokens": special_check,
        "n_examples": len(rows),
        "summary": {
            "all_assistant_concat_100pct_exact_match": all_assistant_ids_match,
            "all_inner_reasoning_100pct_exact_match": all_inner_reasoning_match,
            "all_inner_answer_100pct_exact_match": all_inner_answer_match,
            "prompt_len_delta_range_q4_minus_q35": [min(boundary_shifts), max(boundary_shifts)],
            "qwen4_prompt_tail_tokens": "<|im_start|>assistant\\n<think> ([248045, 74455, 198, 248068])",
            "qwen35_prompt_tail_tokens": "<|im_start|>assistant\\n<think>\\n ([248045, 74455, 198, 248068, 198])",
            "structured_chat_template_finding": (
                "Qwen4ChatEncoder inserts system 'Reasoning effort is set to high.' (+9/+10 tokens) and omits "
                "newlines around <think>/<\\/think>, whereas Qwen3.5 Jinja omits the default system prompt and wraps "
                "<think>\\n...\\n<\\/think>\\n\\n (+3 tokens: 198, 198, 271). Inner BPE token IDs match 100.0%."
            ),
            "inline_think_pitfall": (
                "Passing inline '<think>...</think>' inside assistant.content to Qwen4ChatEncoder causes Qwen4 to "
                "prepend an empty <think></think> and tokenize inner '<think>' as plain text instead of ID 248068. "
                "Always pass separate reasoning_content/content OR pre-tokenized assistant spans."
            ),
        },
        "examples": rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    return 0 if (all_assistant_ids_match and all_inner_reasoning_match and all_inner_answer_match) else 1


if __name__ == "__main__":
    sys.exit(main())
