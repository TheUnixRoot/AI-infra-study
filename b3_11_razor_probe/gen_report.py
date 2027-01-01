"""Tables from the generation runs (gen_eval.py) -> artifacts/gen_summary.{json,md}.

  python gen_report.py --humaneval HumanEval.jsonl.gz

The 35B and K=144 code answers are the ones b3_5 saved (vLLM FP8); they are re-scored here on the same problems.
"strict" is b3_5's scorer as it is. "lone fence" also accepts an answer whose code block has only one ``` mark:
v3 often writes the code and closes a block it never opened, which the scorer turns into a syntax error.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
REPO = HERE.parent
sys.path.insert(0, str(REPO / "b3_5_qwen4_ladder" / "scripts"))
import score_gen  # noqa: E402

BROKEN = {51, 61, 83}                     # probes excluded everywhere in this folder
MODELS = {"35B": "35B (respuestas de b3_5)", "v3": "48 expertos · v3 con healing", "128": "128 expertos · sin healing",
          "v3_full": "48 expertos · v3 · tabla completa del 35B en disco (Q8_0)",
          "128_full": "128 expertos · tabla completa del 35B en disco (Q8_0)",
          "128_q4": "128 expertos · tabla completa en disco (Q4_0)",
          "K144": "K=144 de b3_5 (sus respuestas)"}
RUNS = {"v3": "v3", "128": "reapsum128", "v3_full": "v3_plefull", "128_full": "reapsum128_plefull",
        "128_q4": "reapsum128_plefull_q4"}
PAIRS = [("128", "v3"), ("v3_full", "v3"), ("128_full", "128"), ("128_full", "v3_full"), ("128_q4", "128_full")]


def lone_fence(text: str) -> str:
    t = score_gen.strip_think(text)
    if t.count("```") == 1:
        a, b = t.split("```")
        t = "```python\n" + (a if "def " in a else re.sub(r"^\s*python\s*\n", "", b)) + "\n```"
    return t


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    x = sum(i and not j for i, j in zip(a, b))
    y = sum(j and not i for i, j in zip(a, b))
    p = min(1.0, 2 * sum(math.comb(x + y, k) for k in range(min(x, y) + 1)) / 2 ** (x + y)) if x + y else 1.0
    return {"only_first": x, "only_second": y, "p_exact": round(p, 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--humaneval", type=Path, required=True)
    a = ap.parse_args()
    with gzip.open(a.humaneval, "rt", encoding="utf-8") as fh:
        problems = {p["task_id"]: p for p in map(json.loads, fh)}

    runs = {m: json.loads((ART / f"gen_{t}.json").read_text(encoding="utf-8")) for m, t in RUNS.items()}
    texts = {m: {h["task_id"]: h["text"] for h in r["humaneval"]} for m, r in runs.items() if r.get("humaneval")}
    for m, rung in (("35B", "0"), ("K144", "1b")):
        path = REPO / "b3_5_qwen4_ladder" / "artifacts" / f"gen_{rung}.jsonl"
        with path.open(encoding="utf-8") as fh:
            texts[m] = {x["id"].split(":", 1)[1]: x["text"] for x in map(json.loads, fh) if x["suite"] == "humaneval"}
    tasks = [t for t in problems if t in texts["128"]]
    assert all(set(t) == set(tasks) for m, t in texts.items() if m in RUNS), "runs used different problems"

    def passes(text: str, t: str, fix: bool) -> bool:
        item = {"kind": "code_humaneval", "extra": {k: problems[t][k] for k in ("prompt", "test", "entry_point")}}
        return score_gen.score_code_item(item, lone_fence(text) if fix else text)

    code = {m: {mode: [passes(texts[m][t], t, mode == "lone_fence") for t in tasks] for mode in ("strict", "lone_fence")}
            for m in MODELS if m in texts}
    facts = {m: [p["ok"] for i, p in enumerate(runs[m]["probes"]) if i not in BROKEN] for m in RUNS}
    torch = {**json.loads((ART / "razor_probe.json").read_text(encoding="utf-8"))["results"],
             **json.loads((ART / "razor_probe_ple.json").read_text(encoding="utf-8"))["results"]}
    agree = {}
    for m, name in (("v3", "v3"), ("128", "reapsum128_compact"), ("v3_full", "v3_plexact"), ("128_full", "reapsum128")):
        ref = [p["ok"] for i, p in enumerate(torch[name]["probes"]) if i not in BROKEN]
        agree[m] = {"llama_cpp": sum(facts[m]), "torch": sum(ref), "same_verdict": sum(x == y for x, y in zip(facts[m], ref)),
                    "n": len(ref)}
    v3_published = json.loads((REPO / "b3_4_qwen4_9b_surgery" / "artifacts" / "battery_v3_q4km.json").read_text(encoding="utf-8"))

    out = {
        "humaneval_tasks": len(tasks),
        "humaneval_passed": {m: {k: sum(v) for k, v in c.items()} for m, c in code.items()},
        "humaneval_mcnemar": {f"{x} vs {y}": {k: mcnemar(code[x][k], code[y][k]) for k in ("strict", "lone_fence")}
                              for x, y in PAIRS if x in code and y in code},
        "humaneval_cut_at_768_tokens": {m: sum(h["finish"] == "length" for h in runs[m]["humaneval"]) for m in texts if m in runs},
        "facts": {m: sum(v) for m, v in facts.items()}, "facts_n": len(facts["128"]),
        "facts_mcnemar": {f"{x} vs {y}": mcnemar(facts[x], facts[y]) for x, y in PAIRS},
        "facts_vs_teacher_forced": agree,
        "battery": {m: {"correct": runs[m]["battery"]["correct"], "loops": runs[m]["battery"]["loops"]} for m in runs},
        "battery_v3_published": v3_published["correct"],
        "battery_v3_same_verdicts": sum(x["ok"] == y["ok"] for x, y in zip(runs["v3"]["battery"]["results"], v3_published["results"])),
        "tokens_per_s_open_128": round(sum(o["tokens"] for o in runs["128"]["open"]) / sum(o["seconds"] for o in runs["128"]["open"]), 1),
    }
    (ART / "gen_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    n = out["facts_n"]
    md = ["| Modelo | Batería (12) | Datos (de %d) | HumanEval estricto (%d) | HumanEval, cerca suelta |" % (n, len(tasks)),
          "|---|---:|---:|---:|---:|"]
    for m, label in MODELS.items():
        bat = out["battery"].get(m, {}).get("correct", "—")
        fac = out["facts"].get(m, "—")
        he = out["humaneval_passed"].get(m, {"strict": "—", "lone_fence": "—"})
        md.append(f"| {label} | {bat} | {fac} | {he['strict']} | {he['lone_fence']} |")
    (ART / "gen_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
