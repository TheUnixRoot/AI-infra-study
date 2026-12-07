"""Ledger GLOBAL de la sesion para la API de Anthropic: tope duro de 40 EUR en total (decision del usuario, 2026-12-07).

Los 15,77 EUR ya gastados por los workers W1 (9,10) y W2 (6,67) cuentan DENTRO de los 40 EUR (lectura conservadora de "el tope fijo de toda la sesion").
Todo lo que llame a la API (api_validator.py, health_check.py, workers) debe pasar por `get_ledger()`: se corta al 97 % (kill) y avisa al 90 % (soft).
Los subagentes de Claude Code (Opus) NO se pueden medir aqui: su consumo va por el plan del usuario, no por esta clave. Se registra aparte como llamadas de subagente.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_chatroom.orchestrator import BudgetLedger  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "research_chatroom" / "room_state"
PATH = STATE / "session_budget.json"
SESSION_CAP_EUR = 40.0
PRELOADED_EUR = 15.77            # W1 9.10 + W2 6.67 (ledgers de b3_1_hadamard_bonsai/.worker_room y b3_6_prelude_prune_n3a1/.worker_room)


def get_ledger() -> BudgetLedger:
    STATE.mkdir(parents=True, exist_ok=True)
    if not PATH.exists():
        led = BudgetLedger(spend_path=PATH, max_eur=SESSION_CAP_EUR, soft_stop_ratio=0.90, hard_kill_ratio=0.97)
        led.total_eur = PRELOADED_EUR
        led.total_usd = PRELOADED_EUR * led.usd_per_eur
        led.save()
        note = json.loads(PATH.read_text(encoding="utf-8"))
        note["preloaded_eur"] = PRELOADED_EUR
        note["preloaded_note"] = "W1 9.10 + W2 6.67 EUR (workers cerrados); cuentan dentro del tope de 40 EUR"
        PATH.write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
    led = BudgetLedger(spend_path=PATH, max_eur=SESSION_CAP_EUR, soft_stop_ratio=0.90, hard_kill_ratio=0.97)
    return led


def remaining(led: BudgetLedger | None = None) -> float:
    led = led or get_ledger()
    return max(0.0, led.max_eur * led.hard_kill_ratio - led.total_eur)


if __name__ == "__main__":
    l = get_ledger()
    print(json.dumps({"cap_eur": l.max_eur, "spent_eur": round(l.total_eur, 4), "remaining_before_kill_eur": round(remaining(l), 4), "calls": l.calls,
                      "soft_stop": l.should_soft_stop(), "hard_kill": l.should_hard_kill()}, indent=1))
