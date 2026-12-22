#!/usr/bin/env python3
"""Informe GRATUITO y offline del crédito de Modal del mes: suma los dos ledgers y lo compara con el reparto del pipeline.

    python infra/modal-train/ledger_report.py [--month 2026-12]

No llama a Modal. Contrasta siempre la cifra con el panel de Modal (manda el panel).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import modal_budget as B


def rows(month: str) -> list[tuple[str, str, str, float]]:
    out = []
    for e in B.ledger_entries():
        # `panel_total` no es un lanzamiento (no tiene GPU): es la lectura del panel que usa committed_all_usd.
        if e.get("month") == month and e.get("job") != "panel_total":
            out.append(("A", e["job"], e["gpu"], float(e.get("actual_usd", e.get("worst_case_usd", 0.0)))))
    if B.LEDGER_B.exists():
        for x in B.LEDGER_B.read_text(encoding="utf-8").splitlines():
            if x.strip():
                e = json.loads(x)
                if str(e.get("ts_utc", ""))[:7] == month:
                    out.append(("B", e["phase"], e["gpu"], float(e.get("est_usd", 0.0))))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default=B.month_key())
    a = ap.parse_args()
    rs = rows(a.month)
    by_gpu: dict[str, float] = defaultdict(float)
    for _, _, g, usd in rs:
        by_gpu[g] += usd
    spent = B.committed_all_usd(a.month)
    panel = any(e.get("month") == a.month and e.get("job") == "panel_total" for e in B.ledger_entries())
    detail = "manda panel_total" if panel else f"ledger A {B.committed_usd(a.month):.2f} + ledger B {B.committed_b_usd(a.month):.2f}"
    print(f"Mes {a.month}: {len(rs)} lanzamientos, {spent:.2f} $ comprometidos ({detail})")
    for g, usd in sorted(by_gpu.items(), key=lambda kv: -kv[1]):
        print(f"  {g:8s} {usd:6.2f} $")
    if panel:
        print("  (desglose por lanzamiento: no tiene por qué sumar el total del panel)")
    print(f"Crédito {B.MONTHLY_CREDIT_USD:.0f} $ · tope workspace {B.WORKSPACE_CAP_USD:.0f} $ · reserva de servido {B.SERVING_RESERVE_USD:.0f} $")
    print(f"Disponible para experimentos: {B.experiments_limit_usd() - spent:.2f} $ (de {B.experiments_limit_usd():.2f} $)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
