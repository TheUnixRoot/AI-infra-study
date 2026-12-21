"""Lógica de presupuesto y preflight de Modal, sin importar `modal` (testeable offline: tests/test_modal_train.py).

Reglas (AGENTS.md §5.9 extendido a Modal):
  * Un paso de pago cada vez, descrito por un job en jobs/<nombre>.json.
  * Peor caso = tarifa de catálogo × max_minutes; tiene que caber en el max_usd del job Y en el crédito que queda en el mes
    según ledger.jsonl (crédito Starter: 30 $/mes; nada se paga fuera de él).
  * modal_app.py se niega a lanzar sin preflight_ok.json para ese job y ese hash de bundle.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
JOBS = HERE / "jobs"
LEDGER = HERE / "ledger.jsonl"
PREFLIGHT = HERE / "preflight_ok.json"
MONTHLY_CREDIT_USD = 30.0
WORKSPACE_CAP_USD = 28.0
# Catálogo de modal.com/pricing consultado el 2026-12-16 (USD/h; se recalcula por segundo). Revisar antes de cada mes.
RATE_USD_H = {"L4": 0.74, "L40S": 1.99, "A100-80GB": 2.69, "H100": 4.29, "H200": 4.99, "CPU": 0.10, "CPU-16G": 0.40}
BUNDLE_DIRS = ["b3_4_qwen4_9b_surgery/train", "b3_5_qwen4_ladder/ladder", "b3_5_qwen4_ladder/train", "infra/modal-train", "b3_9_long_context"]
BUNDLE_EXCLUDE = {"__pycache__", "preflight_ok.json", "ledger.jsonl"}
JOB_KEYS = {"name", "gpu", "max_minutes", "max_usd", "status", "cmd", "purpose"}


def load_job(name: str) -> dict:
    return json.loads((JOBS / f"{name}.json").read_text(encoding="utf-8"))


def validate_job(job: dict) -> list[str]:
    errs = [f"falta '{k}'" for k in sorted(JOB_KEYS - set(job))]
    if errs:
        return errs
    if job["gpu"] not in RATE_USD_H:
        errs.append(f"gpu desconocida {job['gpu']!r}")
    if job["status"] != "ready":
        errs.append(f"job en estado {job['status']!r}: solo se lanzan jobs 'ready'")
    if not (0 < job["max_minutes"] <= 24 * 60):
        errs.append("max_minutes fuera de (0, 1440] (timeout máximo de Modal: 24 h)")
    if job.get("trains") and not job.get("gate0_local"):
        errs.append("un job que entrena necesita 'gate0_local' (Gate 0 en la GTX 1050)")
    if job.get("trains") and not job.get("resume_test_local"):
        errs.append("un job que entrena necesita 'resume_test_local' (las GPU de Modal son interrumpibles)")
    if not errs and worst_case_usd(job) > job["max_usd"]:
        errs.append(f"peor caso {worst_case_usd(job):.2f} $ > max_usd {job['max_usd']:.2f} $")
    return errs


def worst_case_usd(job: dict) -> float:
    return round(RATE_USD_H[job["gpu"]] * job["max_minutes"] / 60.0, 2)


def month_key(when: dt.date | None = None) -> str:
    return (when or dt.date.today()).strftime("%Y-%m")


def ledger_entries(path: Path = LEDGER) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def committed_usd(month: str, path: Path = LEDGER) -> float:
    """Gasto comprometido del mes: el real si está anotado (actual_usd), si no el peor caso del lanzamiento."""
    tot = 0.0
    for e in ledger_entries(path):
        if e.get("month") == month:
            tot += float(e.get("actual_usd", e.get("worst_case_usd", 0.0)))
    return round(tot, 2)


def effective_limit_usd() -> float:
    return min(MONTHLY_CREDIT_USD, WORKSPACE_CAP_USD)


def credit_check(job: dict, month: str, path: Path = LEDGER) -> list[str]:
    lim = effective_limit_usd()
    left = round(lim - committed_usd(month, path), 2)
    wc = worst_case_usd(job)
    return [] if wc <= left else [f"peor caso {wc:.2f} $ > saldo efectivo restante del mes {month} ({left:.2f} $, tope {lim:.2f} $): parar"]


def bundle_sha(repo: Path = REPO) -> str:
    h = hashlib.sha256()
    for d in BUNDLE_DIRS:
        for f in sorted((repo / d).rglob("*")):
            if f.is_file() and not (set(f.relative_to(repo).parts) & BUNDLE_EXCLUDE) and f.name not in BUNDLE_EXCLUDE:
                h.update(str(f.relative_to(repo).as_posix()).encode())
                h.update(f.read_bytes())
    return h.hexdigest()


def preflight_matches(job: dict, path: Path = PREFLIGHT, repo: Path = REPO) -> list[str]:
    if not path.exists():
        return ["no hay preflight_ok.json: ejecuta python infra/modal-train/preflight_modal.py --job <nombre>"]
    ok = json.loads(path.read_text(encoding="utf-8"))
    errs = []
    if ok.get("job") != job["name"]:
        errs.append(f"el preflight es de {ok.get('job')!r}, no de {job['name']!r}")
    if ok.get("bundle_sha") != bundle_sha(repo):
        errs.append("el bundle cambió después del preflight: repítelo")
    return errs


def ledger_append(entry: dict, path: Path = LEDGER) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
