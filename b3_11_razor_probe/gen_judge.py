"""Blind grading of the Spanish/English requests (gen_langs.py).

  python gen_judge.py blind --out DIR       # DIR/judge_{1,2}.json: the answers of both models, shuffled, unlabelled
  python gen_judge.py score VERDICTS.json   # {"judge_1": [...], "judge_2": [...]} -> artifacts/gen_judged.{json,md}

Two independent passes by AI agents (each split between two agents) that saw only their own blind file: a second
opinion, not ground truth. Counts are given when both passes say yes, and when at least one does.

VERDICTS.json holds, per answer: id, language_ok, broken, task ("ok" | "partial" | "fail"), usable, note. Criteria:
  language_ok  written in the language of the request (code, names and borrowed terms do not count against it)
  broken       visibly defective: degenerate repetition, non-existent or garbled words, languages mixed mid-text, mangled
               markdown such as unmatched **; being cut off at the length limit is not broken
  task         "ok" with no material factual, arithmetic or logical error; "partial" mostly done with an error or
               omission that matters; "fail" wrong, off-topic or not done
  usable       a normal user would accept the answer as it is
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
MODELS = {"v3": "48 · v3 con healing · tabla compacta", "v3_plefull": "48 · v3 con healing · tabla completa en disco",
          "reapsum128": "128 · sin healing · tabla compacta", "reapsum128_plefull": "128 · sin healing · tabla completa en disco"}
PAIRS = [("reapsum128", "v3"), ("v3_plefull", "v3"), ("reapsum128_plefull", "reapsum128"),
         ("reapsum128_plefull", "v3_plefull")]


def load() -> dict[str, dict]:
    items = {}
    for tag in MODELS:
        for x in json.loads((ART / f"gen_langs_{tag}.json").read_text(encoding="utf-8"))["items"]:
            key = f"{tag}|{x['task']}|{x['lang']}|{x['mode']}"
            items["A" + hashlib.sha256(key.encode()).hexdigest()[:8]] = {**x, "model": tag}
    assert len(items) == 48 * len(MODELS), len(items)
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("blind", "score"))
    ap.add_argument("verdicts", nargs="?", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    items = load()
    if a.action == "blind":
        a.out.mkdir(parents=True, exist_ok=True)
        for judge in (1, 2):
            ids = sorted(items)
            random.Random(judge).shuffle(ids)
            rows = [{"id": i, "request": items[i]["prompt"], "answer": items[i]["text"],
                     "cut_off_at_length_limit": items[i]["finish"] == "length"} for i in ids]
            (a.out / f"judge_{judge}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{len(items)} answers in {a.out}")
        return 0

    verdicts = json.loads(a.verdicts.read_text(encoding="utf-8"))
    by_judge = {j: {v["id"]: v for v in rows} for j, rows in verdicts.items()}
    assert len(by_judge) == 2 and all(set(v) == set(items) for v in by_judge.values()), "a grader skipped answers"
    one, two = by_judge.values()
    checks = {"usable": lambda v: v["usable"], "task_ok": lambda v: v["task"] == "ok",
              "broken": lambda v: v["broken"], "wrong_language": lambda v: not v["language_ok"]}
    cells = {}
    for tag in MODELS:
        for lang, mode in (("es", "greedy"), ("es", "sampled"), ("en", "greedy")):
            ids = [i for i, x in items.items() if x["model"] == tag and x["lang"] == lang and x["mode"] == mode]
            cell = {"n": len(ids),
                    "loop_detector": sum(items[i]["loop"] for i in ids),
                    "unclosed_bold": sum(items[i]["unclosed_bold"] for i in ids),
                    "expected_string": [sum(bool(items[i]["has_expected"]) for i in ids),
                                        sum(items[i]["has_expected"] is not None for i in ids)]}
            for name, f in checks.items():
                cell[name] = {"both": sum(f(one[i]) and f(two[i]) for i in ids),
                              "either": sum(f(one[i]) or f(two[i]) for i in ids)}
            cells[f"{tag}|{lang}|{mode}"] = cell
    agreement = {n: round(sum(f(one[i]) == f(two[i]) for i in items) / len(items), 3) for n, f in checks.items()}
    # paired, per request: yes from both graders in one model and not in the other
    paired = {"usable": {}, "task_ok": {}}
    for name, table in paired.items():
        f = checks[name]
        for lang, mode in (("es", "greedy"), ("es", "sampled"), ("en", "greedy")):
            ok = {(x["model"], x["task"]): f(one[i]) and f(two[i])
                  for i, x in items.items() if x["lang"] == lang and x["mode"] == mode}
            tasks = sorted({t for _, t in ok})
            for first, second in PAIRS:
                x = sum(ok[(first, t)] and not ok[(second, t)] for t in tasks)
                y = sum(ok[(second, t)] and not ok[(first, t)] for t in tasks)
                p = min(1.0, 2 * sum(math.comb(x + y, k) for k in range(min(x, y) + 1)) / 2 ** (x + y)) if x + y else 1.0
                table[f"{first} vs {second} | {lang} {mode}"] = {"only_first": x, "only_second": y, "p_exact": round(p, 4)}
    out = {"cells": cells, "grader_agreement": agreement, "paired_usable": paired["usable"],
           "paired_task_ok": paired["task_ok"],
           "verdicts": {j: [{**v, "model": items[v["id"]]["model"], "request": items[v["id"]]["task"],
                             "lang": items[v["id"]]["lang"], "mode": items[v["id"]]["mode"]} for v in rows]
                        for j, rows in verdicts.items()}}
    (ART / "gen_judged.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    md = ["| Modelo · idioma · decodificación | Usable (los dos / alguno) | Tarea bien | Respuesta rota | Otro idioma |",
          "|---|---:|---:|---:|---:|"]
    names = {("es", "greedy"): "español · greedy", ("es", "sampled"): "español · con muestreo",
             ("en", "greedy"): "inglés · greedy"}
    for tag, label in MODELS.items():
        for (lang, mode), name in names.items():
            c = cells[f"{tag}|{lang}|{mode}"]
            md.append(f"| {label} · {name} | " + " | ".join(
                f"{c[k]['both']} / {c[k]['either']}" for k in ("usable", "task_ok", "broken", "wrong_language"))
                + " |")
    (ART / "gen_judged.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print("agreement", agreement)
    for name, table in paired.items():
        print(name, json.dumps(table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
