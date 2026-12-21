#!/usr/bin/env python3
"""Paquete fijo del carril generativo (§2): el MISMO conjunto de ítems, prompts y muestreo para todos los peldaños.

  python scripts/build_gen_pack.py --out data/gen_pack.jsonl [--n-mc 400] [--n-finqa 300]

Cada línea: {"id", "suite", "kind": mc|code_humaneval|code_mbpp|numeric|open|writing, "lang", "domain", "messages", "gold", "extra"}.
Suites del macro-QA (PLAN §2): headqa_es, medmcqa, finqa, humaneval, mbpp, mmlu_prox_es, benchmark_v2 (rúbrica, se puntúa aparte)
+ escritura (juez pareado, eval/ESCRITURA_PROTOCOL.md). LegalBench: solo tareas sin NC (--legalbench-tasks); vacío por defecto.
Muestreo (cabecera del paquete, sampling.json): greedy sin <think> para mc/numeric/code/open; ESCRITURA según su protocolo.
Selección determinista: sha256(id) ordena los ítems y se toman los N primeros (no hay RNG).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
LETTERS = "ABCDEFGHIJ"
SAMPLING = {
    "default": {"temperature": 0.0, "top_p": 1.0, "seed": 1234, "max_tokens": 384, "enable_thinking": False},
    "code": {"temperature": 0.0, "top_p": 1.0, "seed": 1234, "max_tokens": 768, "enable_thinking": False},
    "open": {"temperature": 0.0, "top_p": 1.0, "seed": 1234, "max_tokens": 1024, "enable_thinking": False},
    "writing": {"temperature": 0.7, "top_p": 0.95, "seed": 1234, "max_tokens": 512, "enable_thinking": False},
}
MC_INSTR = {"es": "Responde únicamente con la letra de la opción correcta.", "en": "Answer with the letter of the correct option only."}
PROX_DOMAIN = {"biology": "CIENCIA", "chemistry": "CIENCIA", "physics": "CIENCIA", "computer science": "CODIFICACION",
               "economics": "FINANZAS", "business": "FINANZAS", "law": "LEGAL", "health": "LONGEVIDAD"}


def manifest_rev(ds: str) -> str:
    m = {d["id"]: d for d in json.loads((HERE / "datasets_manifest.json").read_text(encoding="utf-8"))["datasets"]}
    if ds not in m or not m[ds].get("revision"):
        raise SystemExit(f"{ds} sin revisión fijada en datasets_manifest.json")
    return m[ds]["revision"]


def parquet(ds: str, f: str):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    return pd.read_parquet(hf_hub_download(ds, f, repo_type="dataset", revision=manifest_rev(ds)))


def take(items: list[dict], n: int) -> list[dict]:
    return sorted(items, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())[:n] if n else items


def mc(id_, suite, lang, domain, q, opts, gold_idx) -> dict:
    body = q.strip() + "\n" + "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts))
    return {"id": id_, "suite": suite, "kind": "mc", "lang": lang, "domain": domain,
            "messages": [{"role": "user", "content": f"{MC_INSTR[lang]}\n\n{body}"}], "gold": LETTERS[gold_idx],
            "extra": {"n_options": len(opts)}}


def headqa(n):
    df = parquet("EleutherAI/headqa", "es/test.parquet")
    out = []
    for r in df.itertuples():
        ans = ast.literal_eval(r.answers.replace("}\n {", "}, {").replace("} {", "}, {")) if isinstance(r.answers, str) else list(r.answers)
        ans = sorted(ans, key=lambda a: int(a["aid"]))
        gold = [i for i, a in enumerate(ans) if int(a["aid"]) == int(r.ra)][0]
        dom = {"biology": "CIENCIA", "chemistry": "CIENCIA", "nursery": "LONGEVIDAD", "medicine": "LONGEVIDAD",
               "pharmacology": "LONGEVIDAD", "psychology": "LONGEVIDAD"}.get(r.category, "LONGEVIDAD")
        out.append(mc(f"headqa:{r.name}:{r.qid}", "headqa_es", "es", dom, r.qtext, [a["atext"] for a in ans], gold))
    return take(out, n)


def medmcqa(n):
    df = parquet("openlifescienceai/medmcqa", "data/validation-00000-of-00001.parquet")
    out = [mc(f"medmcqa:{r.id}", "medmcqa", "en", "LONGEVIDAD", r.question, [r.opa, r.opb, r.opc, r.opd], int(r.cop))
           for r in df.itertuples() if r.choice_type == "single"]
    return take(out, n)


def mmlu_prox(n):
    df = parquet("li-lab/MMLU-ProX", "es/test-00000-of-00001.parquet")
    out = []
    for r in df.itertuples():
        dom = PROX_DOMAIN.get(r.category)
        if not dom:
            continue
        opts = [getattr(r, f"option_{i}") for i in range(10)]
        opts = [o for o in opts if isinstance(o, str) and o.strip() and o.strip().lower() != "nan"]
        out.append(mc(f"mmluprox_es:{r.question_id}", "mmlu_prox_es", "es", dom, r.question, opts, int(r.answer_index)))
    return take(out, n)


def finqa(n):
    df = parquet("bevaya/FinQA", "data/test-00000-of-00001.parquet")
    out = []
    for r in df.itertuples():
        ctx = f"{r.pre_text}\n\nTABLE:\n{r.table_ori}\n\n{r.post_text}"
        out.append({"id": f"finqa:{r.id}", "suite": "finqa", "kind": "numeric", "lang": "en", "domain": "FINANZAS",
                    "messages": [{"role": "user", "content": f"{ctx[:6000]}\n\nQuestion: {r.question}\n"
                                  "Answer with the final number only (no units, no words)."}],
                    "gold": str(r.exe_ans if str(r.exe_ans) not in ("", "nan") else r.answer), "extra": {}})
    return take(out, n)


def humaneval():
    df = parquet("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet")
    return [{"id": f"humaneval:{r.task_id}", "suite": "humaneval", "kind": "code_humaneval", "lang": "en", "domain": "CODIFICACION",
             "messages": [{"role": "user", "content": "Complete the following Python function. Return the full function in a single "
                           f"```python``` block and nothing else.\n\n```python\n{r.prompt}```"}],
             "gold": "", "extra": {"prompt": r.prompt, "test": r.test, "entry_point": r.entry_point}} for r in df.itertuples()]


def mbpp():
    df = parquet("google-research-datasets/mbpp", "sanitized/test-00000-of-00001.parquet")
    out = []
    for r in df.itertuples():
        tests = list(r.test_list)
        out.append({"id": f"mbpp:{r.task_id}", "suite": "mbpp", "kind": "code_mbpp", "lang": "en", "domain": "CODIFICACION",
                    "messages": [{"role": "user", "content": f"{r.prompt}\nYour code should pass this test:\n{tests[0]}\n"
                                  "Return only the Python code in a single ```python``` block."}],
                    "gold": "", "extra": {"tests": tests, "imports": list(r.test_imports)}})
    return out


def own_open(splits: Path) -> list[dict]:
    out = []
    for line in open(splits / "holdout.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["id"].startswith("bench:"):
            out.append({"id": r["id"], "suite": "benchmark_v2", "kind": "open", "lang": r["lang"], "domain": r["domain"],
                        "messages": r["messages"], "gold": "", "extra": {"family": r.get("family")}})
        elif r["id"].startswith("esc:"):
            out.append({"id": r["id"], "suite": "escritura", "kind": "writing", "lang": r["lang"], "domain": "ESCRITURA",
                        "messages": r["messages"], "gold": "", "extra": {}})
    return out


def legalbench(tasks: list[str]) -> list[dict]:
    """LegalBench tiene licencia por tarea: no se añade ninguna hasta fijar en el manifiesto cuáles no son NC."""
    if tasks:
        raise SystemExit("LegalBench: fija primero en el manifiesto las tareas sin NC antes de añadirlas")
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "data" / "gen_pack.jsonl")
    ap.add_argument("--splits", type=Path, default=HERE / "data" / "splits_own")
    ap.add_argument("--n-mc", type=int, default=400)
    ap.add_argument("--n-finqa", type=int, default=300)
    ap.add_argument("--legalbench-tasks", nargs="*", default=[])
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    items = (headqa(a.n_mc) + medmcqa(a.n_mc) + mmlu_prox(a.n_mc) + finqa(a.n_finqa) + humaneval() + mbpp()
             + own_open(a.splits) + legalbench(a.legalbench_tasks))
    ids = [r["id"] for r in items]
    if len(set(ids)) != len(ids):
        raise SystemExit("ids repetidos en el paquete")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        for r in items:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(a.out.read_bytes()).hexdigest()
    counts = {}
    for r in items:
        counts[r["suite"]] = counts.get(r["suite"], 0) + 1
    head = {"pack_sha256": sha, "items": len(items), "suites": counts, "sampling": SAMPLING,
            "sampling_by_kind": {"mc": "default", "numeric": "default", "code_humaneval": "code", "code_mbpp": "code",
                                 "open": "open", "writing": "writing"},
            "sources": {ds: manifest_rev(ds) for ds in ("EleutherAI/headqa", "openlifescienceai/medmcqa", "li-lab/MMLU-ProX",
                                                         "bevaya/FinQA", "openai/openai_humaneval", "google-research-datasets/mbpp")}}
    (a.out.parent / "gen_pack_header.json").write_text(json.dumps(head, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "artifacts" / "gen_pack_header.json").write_text(json.dumps(head, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: head[k] for k in ("items", "suites", "pack_sha256")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
