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
LEDGER_B = REPO / "b3_6_micro_llm_distill" / "ledger_b.jsonl"   # esquema distinto: ts_utc / est_usd (el crédito de Modal es uno solo)
PREFLIGHT = HERE / "preflight_ok.json"
MONTHLY_CREDIT_USD = 30.0
WORKSPACE_CAP_USD = 28.0
# Reserva para servir en producción (escala a 0 + cold starts): los experimentos no pueden comerse este margen.
# Mismo valor que demo_serving_budget_usd_mo de b3_6_micro_llm_distill/cost_model.json.
SERVING_RESERVE_USD = 8.0
# Excepciones por mes (decididas por el dueño, no se heredan): diciembre 2026 la reserva es orientativa y se baja a 3 $ SOLO ese mes.
SERVING_RESERVE_OVERRIDES = {"2026-12": 3.0}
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
    if not isinstance(job.get("extra_rate_usd_h", 0.0), (int, float)) or job.get("extra_rate_usd_h", 0.0) < 0:
        errs.append("extra_rate_usd_h debe ser un número >= 0")
    if job.get("trains") and not job.get("gate0_local"):
        errs.append("un job que entrena necesita 'gate0_local' (Gate 0 en la GTX 1050)")
    if job.get("trains") and not job.get("resume_test_local"):
        errs.append("un job que entrena necesita 'resume_test_local' (las GPU de Modal son interrumpibles)")
    if not errs and worst_case_usd(job) > job["max_usd"]:
        errs.append(f"peor caso {worst_case_usd(job):.2f} $ > max_usd {job['max_usd']:.2f} $")
    return errs


def worst_case_usd(job: dict) -> float:
    """Tarifa de la GPU + `extra_rate_usd_h` (CPU y RAM reservadas del runner, que la GPU del catálogo no incluye)."""
    return round((RATE_USD_H[job["gpu"]] + float(job.get("extra_rate_usd_h", 0.0))) * job["max_minutes"] / 60.0, 2)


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


def committed_b_usd(month: str, path: Path = LEDGER_B) -> float:
    """Gasto del ledger de B3.6 (est_usd por fase, mes = prefijo de ts_utc)."""
    if not path.exists():
        return 0.0
    tot = 0.0
    for x in path.read_text(encoding="utf-8").splitlines():
        if x.strip():
            e = json.loads(x)
            if str(e.get("ts_utc", ""))[:7] == month:
                tot += float(e.get("est_usd", 0.0))
    return round(tot, 2)


def effective_limit_usd() -> float:
    return min(MONTHLY_CREDIT_USD, WORKSPACE_CAP_USD)


def serving_reserve_usd(month: str | None = None) -> float:
    return SERVING_RESERVE_OVERRIDES.get(month or month_key(), SERVING_RESERVE_USD)


def experiments_limit_usd(month: str | None = None) -> float:
    """Tope para pasos de experimento: tope efectivo menos la reserva de servido (la del mes, con su excepción si la hay)."""
    return round(effective_limit_usd() - serving_reserve_usd(month), 2)


def committed_all_usd(month: str, path: Path = LEDGER, path_b: Path = LEDGER_B) -> float:
    """Gasto comprometido del mes. Si hay una fila `panel_total` (gasto del workspace leído del panel de Modal, que ya incluye los
    jobs pendientes y B3.6), vale ese total más lo lanzado DESPUÉS de esa fila (orden del fichero; en el ledger B, por fecha)."""
    rows = [e for e in ledger_entries(path) if e.get("month") == month]
    idx = max((i for i, e in enumerate(rows) if e.get("job") == "panel_total"), default=None)
    if idx is None:
        return round(committed_usd(month, path) + committed_b_usd(month, path_b), 2)
    noted = str(rows[idx].get("noted", ""))
    tot = float(rows[idx]["actual_usd"])
    for e in rows[idx + 1:]:
        tot += float(e.get("actual_usd", e.get("worst_case_usd", 0.0)))
    if path_b.exists():
        for x in path_b.read_text(encoding="utf-8").splitlines():
            if x.strip():
                e = json.loads(x)
                if str(e.get("ts_utc", ""))[:10] > noted and str(e.get("ts_utc", ""))[:7] == month:
                    tot += float(e.get("est_usd", 0.0))
    return round(tot, 2)


def credit_check(job: dict, month: str, path: Path = LEDGER, path_b: Path = LEDGER_B) -> list[str]:
    """El peor caso tiene que caber en el tope de experimentos (28 $ - reserva de servido) sumando AMBOS ledgers."""
    lim = experiments_limit_usd(month)
    left = round(lim - committed_all_usd(month, path, path_b), 2)
    wc = worst_case_usd(job)
    return [] if wc <= left else [f"peor caso {wc:.2f} $ > saldo de experimentos restante del mes {month} ({left:.2f} $; tope {lim:.2f} $ = "
                                  f"{effective_limit_usd():.0f} $ - {serving_reserve_usd(month):.0f} $ de reserva de servido, ambos ledgers): parar"]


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
