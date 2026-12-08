#!/usr/bin/env python3
"""Worker de IMPLEMENTACION por la API de Anthropic con Claude Fable 5.2 (sin herramientas: recibe ficheros y una especificacion, devuelve ediciones).

    python research_chatroom/fable_worker.py --name fix4b --spec spec.md --files a.py b.sh ... [--round 1] [--cap-eur 3.0] [--effort medium] [--max-tokens 48000]
    [--followup feedback.md]   # ronda siguiente: reenvia la spec + los ficheros ACTUALES + la respuesta anterior + las correcciones del profesor

Gasto: cada llamada se contabiliza en el ledger GLOBAL (research_chatroom/session_budget.py, tope de la sesion 40 EUR, kill al 97 %) con la tarifa de Fable 5.2
(8 USD/MTok entrada, 40 USD/MTok salida; el pensamiento va facturado como salida) y ademas contra un tope propio `--cap-eur` por tarea (acumulado entre rondas en
room_state/fable_worker/<name>_state.json). ANTES de llamar se estima el PEOR caso (entrada estimada + max_tokens al precio de salida) y se rechaza la llamada si no cabe.
No imprime ni guarda la clave. La respuesta completa se guarda en room_state/fable_worker/<name>_r<N>.txt (formato de ediciones de apply_worker_edits.py).
Sin `thinking` (siempre activo en Fable 5.2; cualquier otro valor da 400). Si el modelo se niega (`refusal`) se aborta: NO hay cambio silencioso de modelo (fallbacks off).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_chatroom.orchestrator import build_anthropic_client, extract_text_blocks  # noqa: E402
from research_chatroom.session_budget import get_ledger  # noqa: E402

MODEL = "claude-fable-5-2"
PRICING = {"input": 8.00, "cache_write": 10.00, "cache_read": 0.20, "output": 40.00}      # USD / MTok (Fable 5.2)
OUT = ROOT / "research_chatroom" / "room_state" / "fable_worker"

SYSTEM = """You are the implementation worker in a three-role setup: a manager/auditor (a human-supervised agent) will audit every line you write, run the tests offline, and send
back concrete corrections. You have NO tools: you only see the files pasted in the user message and you must answer ONLY with edit blocks in the exact format described.
Be precise and conservative: change only what the specification requires, keep existing behaviour of every code path not mentioned (other models import this code),
never invent APIs (if you are not sure of a library signature, say so in NOTES and use the most defensive option), and keep NOTES short (max ~25 lines)."""

REVIEW_SYSTEM = """You are an independent, skeptical code reviewer for ML-systems engineering work. You have NO tools: you only see the files and notes pasted in the user message.
Every finding must cite evidence (file and line / exact text). If something cannot be verified from what you see, say "cannot verify" instead of guessing; do not invent problems.
Reason briefly and answer directly: your visible answer must be a single JSON object (no markdown fences):
{"points": [{"id": "...", "verdict": "OK|RISK|BUG|CANNOT_VERIFY", "evidence": "...", "fix": "..."}], "extra_findings": [{"severity": "blocker|major|minor", "evidence": "...", "fix": "..."}], "summary": "..."}
Each text field under 80 words."""

FORMAT = """OUTPUT FORMAT (nothing outside these blocks except short prose in NOTES). Lines that start with '@@@ ' are markers; content must never start a line with '@@@ '.

@@@ EDIT <repo-relative path>
@@@ OLD
<text copied EXACTLY from the provided file (indentation included); it must occur exactly once in that file; keep it as short as is unique>
@@@ NEW
<replacement text>
@@@ END

@@@ CREATE <repo-relative new path>
<complete file content>
@@@ END

@@@ NOTES
<what you changed, risks, what you could not verify>
@@@ END

Several EDIT blocks per file are allowed (applied in order on the result of the previous ones). To delete text use an empty NEW. Do not rewrite whole existing files."""


def read_files(paths: list[str]) -> str:
    chunks = []
    for rel in paths:
        p = ROOT / rel
        txt = p.read_text(encoding="utf-8")
        chunks.append(f"=== FILE: {rel} ({len(txt.splitlines())} lines) ===\n{txt}\n=== END FILE: {rel} ===")
    return "\n\n".join(chunks)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--files", nargs="+", required=True, help="ficheros (relativos al repo) que el worker puede ver/editar")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--followup", type=Path, default=None, help="correcciones del profesor (ronda >= 2)")
    ap.add_argument("--cap-eur", type=float, default=3.0)
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-tokens", type=int, default=32000)
    ap.add_argument("--dry-run", action="store_true", help="solo estima el coste del peor caso y sale")
    ap.add_argument("--review", action="store_true", help="modo REVISOR: system prompt de auditor y respuesta JSON (sin bloques de edicion)")
    ap.add_argument("--fresh", action="store_true", help="ronda >= 2 como tarea NUEVA (sin reenviar la respuesta anterior): mismo estado de gasto, prompt compacto")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    state_path = OUT / f"{a.name}_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"spent_eur": 0.0, "calls": []}
    spec = a.spec.read_text(encoding="utf-8")
    user = f"{spec}\n\n{FORMAT}\n\nCURRENT FILES (the state you must edit; line numbers are not part of the text):\n\n{read_files(a.files)}"
    messages = [{"role": "user", "content": user}]
    if a.round > 1 and not a.fresh:
        prev = OUT / f"{a.name}_r{a.round - 1}.txt"
        if not prev.exists() or a.followup is None:
            print("ronda >= 2 requiere la respuesta anterior y --followup")
            return 2
        messages = [{"role": "user", "content": user}, {"role": "assistant", "content": prev.read_text(encoding="utf-8")},
                    {"role": "user", "content": a.followup.read_text(encoding="utf-8") + "\n\nThe files above are now in the state AFTER the previous edits were applied (re-read them). Answer again with edit blocks ONLY for what still has to change.\n\n" + FORMAT + "\n\nCURRENT FILES:\n\n" + read_files(a.files)}]
    est_in = sum(len(m["content"]) for m in messages) / 3.2                      # tokens estimados (conservador: ~3,2 caracteres/token en codigo)
    usd_per_eur = 1.05
    worst_eur = (est_in * PRICING["input"] + a.max_tokens * PRICING["output"]) / 1e6 / usd_per_eur
    led = get_ledger()
    rec = {"worst_case_eur": round(worst_eur, 3), "est_input_tokens": int(est_in), "spent_eur_task": round(state["spent_eur"], 4), "cap_eur": a.cap_eur,
           "session_spent_eur": round(led.total_eur, 3), "session_cap_eur": led.max_eur}
    print(json.dumps(rec))
    if a.dry_run:
        return 0
    if state["spent_eur"] + worst_eur > a.cap_eur:
        print(f"RECHAZADA: gasto de la tarea {state['spent_eur']:.2f} + peor caso {worst_eur:.2f} > tope {a.cap_eur} EUR (baja --max-tokens o sube --cap-eur con OK)")
        return 3
    if led.should_hard_kill() or led.total_eur + worst_eur > led.max_eur * led.hard_kill_ratio:
        print("RECHAZADA: el ledger de la sesion no deja margen")
        return 3
    client = build_anthropic_client()
    t0 = time.time()
    with client.messages.stream(model=MODEL, max_tokens=a.max_tokens, system=(REVIEW_SYSTEM if a.review else SYSTEM), messages=messages, output_config={"effort": a.effort}) as stream:
        resp = stream.get_final_message()
    led.pricing = dict(PRICING)
    cost = led.record_usage(resp.usage)
    state["spent_eur"] += cost
    u = resp.usage
    call = {"round": a.round, "stop_reason": resp.stop_reason, "cost_eur": round(cost, 4), "seconds": round(time.time() - t0, 1), "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens, "effort": a.effort, "model": getattr(resp, "model", MODEL)}
    state["calls"].append(call)
    text = extract_text_blocks(resp.content)
    (OUT / f"{a.name}_r{a.round}.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    visible_est = int(len(text) / 3.2)                       # tokens visibles estimados; el resto de la salida es razonamiento (facturado como salida)
    call["visible_tokens_est"] = visible_est
    call["reasoning_share_est"] = round(max(0.0, 1 - visible_est / max(1, u.output_tokens)), 2)
    call["task_spent_eur"] = round(state["spent_eur"], 4)
    call["session_spent_eur"] = round(led.total_eur, 3)
    state_path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(call))
    if call["reasoning_share_est"] > 0.7 and not a.review:
        print(f"AVISO: ~{call['reasoning_share_est']:.0%} de la salida fue razonamiento: baja --effort, divide la tarea en trozos o pide brevedad explicita.")
    if resp.stop_reason == "refusal":
        print("El modelo SE NEGO (refusal): abortado, sin fallback de modelo.")
        return 4
    if resp.stop_reason == "max_tokens":
        print("AVISO: respuesta TRUNCADA por max_tokens; las ediciones pueden estar incompletas.")
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
