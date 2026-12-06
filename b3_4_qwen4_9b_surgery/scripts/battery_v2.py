#!/usr/bin/env python
"""Objective coherence battery (12 prompts, greedy, reasoning off) on a GGUF with bin-qwen4. 0 EUR, CPU.

Each prompt has a programmatic correctness check (regex) and a repetition-loop detector. The verdict is computed by code,
never by an LLM: v1's smoke test declared 'all_passed' on garbage because it only checked 'non-empty and finite'.

  python battery_v2.py --model out/gguf/X.gguf --tag v2_q4km
Writes artifacts/battery_<tag>.json and prints pass/loop counts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
CLI = ROOT / "bin-qwen4" / "llama-cli.exe"

BATTERY = [
    ("en_capital", "What is the capital of France? Answer in one short sentence.", [r"Paris"]),
    ("es_capital", "¿Cuál es la capital de España? Responde en una frase corta.", [r"Madrid"]),
    ("sequence", "Complete the sequence: 1, 2, 3, 4,", [r"\b5\b"]),
    ("arith", "What is 17 + 25? Answer with just the number.", [r"\b42\b"]),
    ("chem", "What is the chemical symbol for gold?", [r"\bAu\b"]),
    ("widgets", "If 3 machines make 3 widgets in 3 minutes, how long do 100 machines take to make 100 widgets? Answer briefly.", [r"(?i)\b(3|three) minutes?"]),
    ("py_fib", "Write a Python function fib(n) that returns the n-th Fibonacci number iteratively.", [r"def\s+fib", r"return"]),
    ("py_eval", "What does this Python code print? print(len([3, 3, 5]))", [r"\b3\b"]),
    ("es_tech", "Explica en una frase qué es la latencia en un sistema informático.", [r"(?i)latencia", r"(?i)tiempo|retardo|demora|retraso"]),
    ("translate", "Translate to Spanish: The cat is on the table.", [r"(?i)gato", r"(?i)mesa"]),
    ("summary", "Summarize in one sentence: The Moon orbits the Earth every 27 days and causes tides.", [r"(?i)moon|luna", r"(?i)earth|tierra|tides|mareas"]),
    ("json", 'Return a JSON object with keys "name" and "age" for a person called Ana aged 30.', [r'"name"\s*:\s*"Ana"', r'"age"\s*:\s*30']),
]


def looped(text: str, n: int = 4, limit: int = 5) -> bool:
    w = re.findall(r"\w+|[^\w\s]", text.lower())
    if len(w) < n + 1:
        return False
    c = Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return max(c.values()) >= limit


def run_one(model: Path, prompt: str, n: int, threads: int, timeout: int) -> tuple[str, int, float]:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", TMP=str(ROOT / ".tmp"), TEMP=str(ROOT / ".tmp"))
    env.pop("HF_TOKEN", None)
    cmd = [str(CLI), "-m", str(model), "-c", "2048", "-n", str(n), "-t", str(threads), "--temp", "0", "--jinja", "-st",
           "--simple-io", "--no-display-prompt", "-rea", "off", "-p", prompt]
    t0 = time.time()
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, env=env, cwd=str(ROOT), timeout=timeout)
    so = p.stdout.decode("utf-8", "replace")
    i = so.rfind("\n> ")
    o = so[i:] if i >= 0 else so
    o = re.sub(r"\[ Prompt:.*", "", o, flags=re.S).strip()
    o = o[o.find("\n") + 1:].strip() if o.startswith(">") else o          # drop the echoed prompt line
    return o, p.returncode, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()
    a.model = a.model.resolve()  # llama-cli runs with another cwd
    if not a.model.is_file():
        raise SystemExit(f"modelo no encontrado: {a.model}")
    res = []
    for name, prompt, checks in BATTERY:
        out, rc, dt = run_one(a.model, prompt, a.n, a.threads, a.timeout)
        ok = rc == 0 and all(re.search(c, out) for c in checks)
        res.append({"name": name, "prompt": prompt, "ok": bool(ok), "loop": looped(out), "rc": rc, "seconds": round(dt, 1), "output": out[:600]})
        print(f"{name:11s} ok={int(ok)} loop={int(res[-1]['loop'])} ({dt:.0f}s) :: {out[:90].replace(chr(10), ' ')!r}".encode("ascii", "backslashreplace").decode(), flush=True)
    summ = {"model": a.model.name, "tag": a.tag, "n_prompts": len(res), "correct": sum(r["ok"] for r in res),
            "loops": sum(r["loop"] for r in res), "results": res}
    (ART / f"battery_{a.tag}.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nBATERIA {a.tag}: correctas {summ['correct']}/{summ['n_prompts']} | bucles {summ['loops']}/{summ['n_prompts']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
