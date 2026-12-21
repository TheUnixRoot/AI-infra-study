"""G1-EST (B3.9 Fase 1, CPU, 0 €): error de `estimatePromptTokens` del gateway frente al tokenizer real de Qwen3.5-4B.

Réplica exacta del estimador (`topology-moe-gateway/src/usage.ts`, texto): sum(ceil(len(content) / 3.5)) por mensaje,
con `len` en unidades UTF-16 como `String.length` de JavaScript.
Tokens reales: `apply_chat_template(messages, add_generation_prompt=True)` del tokenizer de `Qwen/Qwen3.5-4B` (lo que
cuenta contra `--max-model-len`). Control cruzado: `prompt_tokens` que devolvió vLLM en producción para los mismos ítems
(`b3_6_micro_llm_distill/artifacts/gen_b1_domain_v2.jsonl`).

    python b3_9_long_context/scripts/estimator_error.py [--n 500] [--seed 1234]
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "b3_5_qwen4_ladder" / "data" / "gen_pack.jsonl"
VLLM = ROOT / "b3_6_micro_llm_distill" / "artifacts" / "gen_b1_domain_v2.jsonl"
OUT = ROOT / "b3_9_long_context" / "artifacts" / "g1_est.json"
MODEL = "Qwen/Qwen3.5-4B"


def js_len(s: str) -> int:
    """`String.length` de JavaScript: unidades UTF-16."""
    return len(s.encode("utf-16-le")) // 2


def estimate(messages: list[dict]) -> int:
    return sum(math.ceil(js_len(m["content"]) / 3.5) for m in messages if isinstance(m.get("content"), str))


def pct(xs: list[float], q: float) -> float:
    """Percentil con interpolación lineal (numpy 'linear')."""
    s = sorted(xs)
    k = (len(s) - 1) * q
    f = math.floor(k)
    return s[f] + (s[min(f + 1, len(s) - 1)] - s[f]) * (k - f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = [json.loads(line) for line in PACK.read_text(encoding="utf-8").splitlines() if line.strip()]
    sample = random.Random(a.seed).sample(rows, a.n)
    vllm = {}
    for line in VLLM.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            vllm[r["id"]] = r.get("prompt_tokens")

    items = []
    for r in sample:
        est = estimate(r["messages"])
        text = tok.apply_chat_template(r["messages"], add_generation_prompt=True, tokenize=False)
        real = len(tok.encode(text, add_special_tokens=False))
        content = sum(len(tok.encode(m["content"], add_special_tokens=False)) for m in r["messages"])
        items.append({"id": r["id"], "suite": r["suite"], "lang": r.get("lang"), "est": est, "real": real,
                      "content_tokens": content, "vllm_prompt_tokens": vllm.get(r["id"])})

    ratios = [i["real"] / i["est"] for i in items]
    cratios = [i["content_tokens"] / i["est"] for i in items]
    match = [i for i in items if i["vllm_prompt_tokens"] is not None]
    by_suite: dict[str, list[float]] = {}
    for i, rt in zip(items, ratios):
        by_suite.setdefault(i["suite"], []).append(rt)
    p95 = pct(ratios, 0.95)
    out = {
        "gate": "G1-EST",
        "measurements": {"estimator.p95_ratio": round(p95, 4)},
        "threshold": "<= 1.15",
        "passed": p95 <= 1.15,
        "n": len(items), "seed": a.seed, "corpus": str(PACK.relative_to(ROOT)).replace("\\", "/"),
        "tokenizer": MODEL, "estimator": "ceil(len_utf16/3.5) por mensaje (src/usage.ts estimatePromptTokens)",
        "ratio_real_over_est": {"p50": round(pct(ratios, .5), 4), "p95": round(p95, 4), "max": round(max(ratios), 4),
                                "min": round(min(ratios), 4), "mean": round(sum(ratios) / len(ratios), 4)},
        "ratio_content_only_over_est": {"p50": round(pct(cratios, .5), 4), "p95": round(pct(cratios, .95), 4),
                                        "max": round(max(cratios), 4)},
        "real_tokens": {"p50": pct([i["real"] for i in items], .5), "max": max(i["real"] for i in items)},
        "p95_ratio_by_min_real_tokens": {str(lo): {"n": len(v), "p95": round(pct(v, .95), 4)} for lo in (256, 512, 1000)
                                         if (v := [i["real"] / i["est"] for i in items if i["real"] >= lo])},
        "p95_ratio_by_suite": {k: {"n": len(v), "p95": round(pct(v, .95), 4)} for k, v in sorted(by_suite.items())},
        "vllm_crosscheck": {"n": len(match),
                            "exact_equal": sum(i["vllm_prompt_tokens"] == i["real"] for i in match),
                            "vllm_minus_real": sorted({i["vllm_prompt_tokens"] - i["real"] for i in match}),
                            "max_abs_diff":max((abs(i["vllm_prompt_tokens"] - i["real"]) for i in match), default=None)},
        "items": items,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
