#!/usr/bin/env python3
"""Validador por API (solo LECTURA, sin herramientas): recibe los scripts y las salidas de UNA FASE y devuelve un veredicto JSON.

Modelo de trabajo (decision del usuario): el MANAGER (yo) escribe y ejecuta los scripts; la API solo VALIDA. La IA puede equivocarse: su veredicto es una
segunda opinion, nunca una prueba; el manager verifica cada incidencia contra el codigo/salida antes de actuar.

    python research_chatroom/api_validator.py --phase qwen4b_p1 --goal "..." --files a.py b.py --outputs run.log --rubric "..."

Gasto: pasa por el ledger global (research_chatroom/session_budget.py, tope 40 EUR en total, kill al 97 %). Resultado en room_state/validations/<fecha>_<fase>.json.
No lee .env ni imprime la clave.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_chatroom.orchestrator import DEFAULT_MODEL, build_anthropic_client, extract_text_blocks  # noqa: E402
from research_chatroom.session_budget import get_ledger, remaining  # noqa: E402

OUT_DIR = ROOT / "research_chatroom" / "room_state" / "validations"
SYSTEM = """\
You are an independent, skeptical validator of ML-systems engineering work. You have NO tools: you only see the files and command outputs pasted below.
The manager wrote the scripts and ran them; you are a second pair of eyes and you CAN BE WRONG, so every finding must cite evidence (file and line, or the exact output text).
Check: correctness and shapes/dimensions, divisibility constraints, special-token handling, simulated or invented numbers, silent shortcuts, paths on C:, secrets,
unbounded RAM/VRAM/disk use, missing error handling, and whether the output actually supports what the manager claims. If something cannot be verified from what you see,
say "cannot verify" instead of guessing. Do not invent problems to look useful.
Be CONCISE: at most 8 issues (most important first), each field under 60 words; your visible answer must fit in about 2500 tokens.
Reply with ONLY one JSON object (no markdown fences):
{"verdict": "APPROVE" | "CONCERNS" | "REJECT", "issues": [{"severity": "blocker|major|minor", "evidence": "...", "why": "...", "fix": "..."}],
 "verified": ["short list of what you did verify from the evidence"], "cannot_verify": ["..."], "summary": "..."}
"""


def read_trunc(p: Path, kb: int, tail: bool) -> str:
    b = p.read_bytes()
    txt = b.decode("utf-8", errors="replace")
    if len(b) > kb * 1024:
        cut = kb * 1024
        txt = ("...[truncated start]...\n" + txt[-cut:]) if tail else (txt[:cut] + "\n...[truncated end]...")
    return txt


def build_prompt(a) -> str:
    parts = [f"PHASE: {a.phase}\nGOAL: {a.goal}\nRUBRIC / WHAT MUST HOLD: {a.rubric or '(general review)'}\n"]
    for f in a.files:
        p = Path(f)
        parts.append(f"\n===== FILE {p.as_posix()} =====\n" + "\n".join(f"{i + 1}: {l}" for i, l in enumerate(read_trunc(p, a.max_kb, False).splitlines())))
    for f in a.outputs:
        p = Path(f)
        parts.append(f"\n===== OUTPUT {p.as_posix()} (tail) =====\n" + read_trunc(p, a.max_kb, True))
    return "\n".join(parts)


def parse(text: str):
    cleaned = re.sub(r"```(?:json)?", "", text or "")
    dec, found = json.JSONDecoder(), None
    for m in re.finditer(r"\{", cleaned):
        try:
            o, _ = dec.raw_decode(cleaned[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(o, dict) and "verdict" in o:
            found = o
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--goal", required=True)
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--outputs", nargs="*", default=[])
    ap.add_argument("--rubric", default="")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-kb", type=int, default=60, help="KB por fichero (entrada)")
    ap.add_argument("--max-call-eur", type=float, default=1.0, help="tope de ESTA llamada (estimado por tamano de entrada)")
    a = ap.parse_args()
    led = get_ledger()
    if led.should_hard_kill():
        print(json.dumps({"error": "BUDGET_KILL", "spent_eur": round(led.total_eur, 4), "cap_eur": led.max_eur}))
        return 3
    prompt = build_prompt(a)
    est_tokens = len(prompt) / 3.2
    est_eur = est_tokens * led.pricing["input"] / 1e6 / led.usd_per_eur + 4000 * led.pricing["output"] / 1e6 / led.usd_per_eur
    if est_eur > a.max_call_eur or est_eur > remaining(led):
        print(json.dumps({"error": "CALL_TOO_EXPENSIVE", "estimated_eur": round(est_eur, 3), "max_call_eur": a.max_call_eur, "remaining_eur": round(remaining(led), 3)}))
        return 4
    client = build_anthropic_client()
    t0 = time.time()
    max_tokens, cost, text, resp = 10000, 0.0, "", None
    for attempt in (1, 2):                      # 2o intento solo si la respuesta salio vacia o cortada por max_tokens (el coste de ambos se contabiliza)
        resp = client.messages.create(model=a.model, max_tokens=max_tokens, system=SYSTEM, messages=[{"role": "user", "content": prompt}], timeout=900.0)   # timeout explicito: evita el guard "usa streaming" del SDK
        cost += led.record_usage(resp.usage)
        text = extract_text_blocks(resp.content)
        if parse(text) is not None or led.should_hard_kill() or remaining(led) < est_eur * 2:
            break                                   # el reintento tampoco puede saltarse el tope
        max_tokens = 24000
    verdict = parse(text) or {"verdict": "UNPARSEABLE", "raw": text[:1500], "raw_full": text, "stop_reason": getattr(resp, "stop_reason", None),
                              "content_types": [getattr(b, "type", "?") for b in (resp.content or [])]}
    rec = {"phase": a.phase, "goal": a.goal, "model": a.model, "files": a.files, "outputs": a.outputs, "cost_eur": round(cost, 4), "seconds": round(time.time() - t0, 1),
           "session_spent_eur": round(led.total_eur, 4), "session_cap_eur": led.max_eur, "created": dt.datetime.now().isoformat(timespec="seconds"), "result": verdict}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{re.sub(r'[^A-Za-z0-9_.-]', '_', a.phase)}.json"
    out.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": verdict.get("verdict"), "issues": [(i.get("severity"), (i.get("evidence") or "")[:140]) for i in verdict.get("issues", [])][:12],
                      "summary": (verdict.get("summary") or "")[:400], "cost_eur": rec["cost_eur"], "session_spent_eur": rec["session_spent_eur"], "saved": out.as_posix()},
                     indent=1, ensure_ascii=False))
    return 0 if verdict.get("verdict") in ("APPROVE", "CONCERNS") else 1


if __name__ == "__main__":
    sys.exit(main())
