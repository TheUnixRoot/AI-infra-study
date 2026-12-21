#!/usr/bin/env python3
"""Preflight GRATUITO antes de cada paso de pago en Modal. Se detiene en el primer fallo y NO lanza nada.

    python infra/modal-train/preflight_modal.py --job m0_smoke

Orden (hereda las lecciones de infra/scaleway-train/LECCIONES_GPU_DE_PAGO.md):
  1 job válido y en estado 'ready'          2 py_compile del bundle                3 tests offline (b3_5 + modal-train)
  4 Gate 0 local en CUDA (GTX 1050)          5 prueba local de reanudación tras matar el proceso (jobs que entrenan)
  6 peor caso <= max_usd y <= crédito del mes (ledger.jsonl)                      7 hash del bundle → preflight_ok.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import py_compile
import subprocess
import sys
import time

import modal_budget as B


def step(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'OK ' if ok else 'FALLO'}] {name}{(' · ' + detail) if detail else ''}", flush=True)
    if not ok:
        raise SystemExit(f"PREFLIGHT FALLIDO en: {name}. No se lanza nada en Modal.")


def run(cmd: list[str], timeout: int = 1800) -> tuple[bool, str]:
    r = subprocess.run(cmd, cwd=B.REPO, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    return r.returncode == 0, (r.stdout + r.stderr)[-2000:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--skip-cuda", action="store_true", help="solo para jobs sin entrenamiento (m0_smoke, sondas)")
    a = ap.parse_args()
    job = B.load_job(a.job)
    errs = B.validate_job(job)
    step("1 job válido", not errs, "; ".join(errs))
    bad = []
    for d in B.BUNDLE_DIRS:
        for f in (B.REPO / d).rglob("*.py"):
            try:
                py_compile.compile(str(f), doraise=True)
            except py_compile.PyCompileError as e:
                bad.append(str(e))
    step("2 py_compile del bundle", not bad, "; ".join(bad)[:500])
    ok, out = run([sys.executable, "-m", "unittest", "tests.test_b3_5_ladder", "tests.test_modal_train"])
    step("3 tests offline", ok, "" if ok else out)
    if job.get("trains"):
        step("4a CUDA local disponible", not a.skip_cuda, "un job que entrena no admite --skip-cuda")
        ok, out = run(job["gate0_local"])
        step("4b Gate 0 local en CUDA", ok, "" if ok else out)
        ok, out = run(job["resume_test_local"])
        step("5 reanudación tras matar el proceso", ok, "" if ok else out)
    month = B.month_key()
    errs = B.credit_check(job, month)
    step("6 presupuesto", not errs, "; ".join(errs) or f"peor caso {B.worst_case_usd(job):.2f} $, "
         f"comprometido en {month} (ledgers A+B): {B.committed_all_usd(month):.2f} / {B.experiments_limit_usd(month):.2f} $ para experimentos "
         f"(crédito {B.MONTHLY_CREDIT_USD:.0f} $, tope workspace {B.WORKSPACE_CAP_USD:.0f} $, reserva de servido {B.serving_reserve_usd(month):.0f} $)")
    sha = B.bundle_sha()
    B.PREFLIGHT.write_text(json.dumps({"job": job["name"], "bundle_sha": sha, "worst_case_usd": B.worst_case_usd(job),
                                       "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                       "unix": int(time.time())}, indent=1), encoding="utf-8")
    step("7 preflight_ok.json", True, sha[:12])
    print(f"Listo. Lanzar (con OK explícito del usuario): modal run infra/modal-train/modal_app.py --job {job['name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
