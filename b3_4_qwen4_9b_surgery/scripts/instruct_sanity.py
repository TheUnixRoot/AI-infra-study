#!/usr/bin/env python
"""Sanidad instruct: 5 prompts FUERA de la bateria de 12, voraz (--temp 0), sobre un GGUF con bin-qwen4. 0 EUR, CPU.

Cada prompt se pasa en DOS modos:
  A) `-rea off`  (el de la bateria): ¿responde conciso y correcto?
  B) razonamiento por defecto (sin `-rea`), tope de 512 tokens: ¿entra en un monologo `<think>` sin cerrar, tras el entrenamiento con OpenR1?
El veredicto es por codigo (regex, json.loads, ast.parse, recuento de palabras, <think> abierto sin cerrar), no por un LLM.

  python instruct_sanity.py --model out/gguf/Qwen4-9B-v3-Q4_K_M.gguf --tag v3_q4km
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
CLI = ROOT / "bin-qwen4" / "llama-cli.exe"

PROMPTS = [
    ("en_fact", "Who wrote the novel Don Quixote? Answer in one short sentence.", "regex", r"Cervantes", 40),
    ("es_fact", "¿Cuántos planetas tiene el sistema solar? Responde en una frase corta.", "regex", r"(?i)\b(8|ocho)\b", 40),
    ("json_strict", 'Return only a JSON object with keys "city" and "country" for the city of Rome. No other text.', "json", None, 60),
    ("py_func", "Write a Python function is_even(n) that returns True if n is even. Reply with code only.", "code", r"def\s+is_even", 120),
    ("everyday", "I have two eggs and need four for a recipe. How many more eggs should I buy? Answer briefly.", "regex", r"(?i)\b(2|two)\b", 50),
]


def run(model: Path, prompt: str, n: int, rea: str | None, threads: int, timeout: int) -> tuple[str, int, float]:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", TMP=str(ROOT / ".tmp"), TEMP=str(ROOT / ".tmp"), CUDA_VISIBLE_DEVICES="-1")
    env.pop("HF_TOKEN", None)
    cmd = [str(CLI), "-m", str(model), "-c", "2048", "-n", str(n), "-t", str(threads), "--temp", "0", "--jinja", "-st", "--simple-io", "--no-display-prompt"]
    if rea:
        cmd += ["-rea", rea]
    cmd += ["-p", prompt]
    t0 = time.time()
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, env=env, cwd=str(ROOT), timeout=timeout)
    so = p.stdout.decode("utf-8", "replace")
    i = so.rfind("\n> ")
    o = so[i:] if i >= 0 else so
    o = re.sub(r"\[ Prompt:.*", "", o, flags=re.S).strip()
    o = o[o.find("\n") + 1:].strip() if o.startswith(">") else o
    return o, p.returncode, time.time() - t0


def strip_fences(t: str) -> tuple[str, bool]:
    m = re.search(r"```(?:\w+)?\s*(.*?)```", t, flags=re.S)
    return (m.group(1).strip(), True) if m else (t.strip(), False)


def judge(kind: str, pat: str | None, out: str) -> dict:
    final = out.split("</think>")[-1].strip() if "</think>" in out else out
    body, fenced = strip_fences(final)
    d = {"fenced": fenced}
    if kind == "regex":
        d["correct"] = bool(re.search(pat, final))
    elif kind == "json":
        try:
            j = json.loads(body)
            d["correct"] = isinstance(j, dict) and set(j) == {"city", "country"} and str(j["city"]).lower() == "rome" and str(j["country"]).lower() == "italy"
            d["strict_no_fence"] = not fenced
        except Exception:  # noqa: BLE001
            d["correct"] = False
    else:
        try:
            ast.parse(body)
            d["correct"] = bool(re.search(pat, body)) and "return" in body
        except SyntaxError:
            d["correct"] = False
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--think-cap", type=int, default=512)
    a = ap.parse_args()
    model = a.model.resolve()
    res = []
    for name, prompt, kind, pat, max_words in PROMPTS:
        row = {"name": name, "prompt": prompt}
        o, rc, dt = run(model, prompt, 192, "off", a.threads, 900)
        words = len(re.findall(r"\S+", o))
        row["A_reasoning_off"] = {"output": o[:500], "rc": rc, "seconds": round(dt, 1), "words": words, "concise": words <= max_words,
                                  "think_tag": "<think>" in o, **judge(kind, pat, o)}
        o2, rc2, dt2 = run(model, prompt, a.think_cap, None, a.threads, 1500)
        opened, closed = "<think>" in o2, "</think>" in o2
        w2 = len(re.findall(r"\S+", o2))
        row["B_reasoning_default"] = {"output_head": o2[:300], "output_tail": o2[-300:], "rc": rc2, "seconds": round(dt2, 1), "words": w2,
                                      "think_open": opened, "think_closed": closed, "unterminated_think": bool(opened and not closed),
                                      "hit_cap_probably": w2 >= 0.6 * a.think_cap, **judge(kind, pat, o2)}
        res.append(row)
        A, B = row["A_reasoning_off"], row["B_reasoning_default"]
        print(f"{name:11s} A: ok={int(A['correct'])} concise={int(A['concise'])} think={int(A['think_tag'])} words={A['words']:3d} ({A['seconds']:.0f}s) | "
              f"B: ok={int(B['correct'])} open={int(B['think_open'])} closed={int(B['think_closed'])} words={B['words']:3d} ({B['seconds']:.0f}s) :: {o[:70].replace(chr(10), ' ')!r}"
              .encode("ascii", "backslashreplace").decode(), flush=True)
    summ = {"model": model.name, "tag": a.tag,
            "A_correct": sum(r["A_reasoning_off"]["correct"] for r in res), "A_concise": sum(r["A_reasoning_off"]["concise"] for r in res),
            "A_think_tags": sum(r["A_reasoning_off"]["think_tag"] for r in res),
            "B_correct": sum(r["B_reasoning_default"]["correct"] for r in res), "B_unterminated_think": sum(r["B_reasoning_default"]["unterminated_think"] for r in res),
            "B_think_opened": sum(r["B_reasoning_default"]["think_open"] for r in res), "results": res}
    (ART / f"instruct_sanity_{a.tag}.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nRESUMEN " + json.dumps({k: v for k, v in summ.items() if k not in ("results", "model")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
