#!/usr/bin/env python3
"""Motor de validación del Coding Gym.

Solo stdlib. Es el MISMO fichero que ejecuta el campus web dentro de Pyodide y el CLI local.
Ejecuta `tests/test_pXX.py` contra `problems/<slug>.py` (tu código) o contra
`99_solutions_locked/coding/<slug>.py` (auditoría). Soporta tests `async def`.

Uso directo:  python gym_runner.py p01_two_sum [--target problems|solutions] [--jsonl]
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import inspect
import io
import json
import os
import sys
import time
import traceback
import unittest
from pathlib import Path

sys.dont_write_bytecode = True  # el código del alumno cambia entre ejecuciones: nada de .pyc obsoletos (mtime de 1 s)

HERE = Path(__file__).resolve().parent
TESTS_DIR = HERE / "tests"
MAX_STDOUT = 3000
MAX_MESSAGE = 1500


def _flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _flatten(item)
        else:
            yield item


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n… (+{len(text) - limit} caracteres)"


def _where(exc: BaseException, slug: str) -> str:
    """Última línea de TU código implicada en el fallo (para orientar sin volcar el traceback entero)."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if slug in f.filename.replace("\\", "/")]
    if not frames:
        return ""
    f = frames[-1]
    code = f" → {f.line.strip()}" if f.line else ""
    return f"{slug}.py:{f.lineno} en {f.name}(){code}"


async def _run_one(test: unittest.TestCase, slug: str) -> dict:
    t0 = time.perf_counter()
    buf = io.StringIO()
    status, message, where = "pass", "", ""
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            test.setUp()
            try:
                out = getattr(test, test._testMethodName)()
                if inspect.isawaitable(out):
                    await out
            finally:
                test.tearDown()
                test.doCleanups()  # addCleanup (p. ej. _gym.keep_shallow) también fuera de unittest.run
        except unittest.SkipTest as e:
            status, message = "skip", str(e)
        except AssertionError as e:
            status, message, where = "fail", str(e), _where(e, slug)
        except KeyboardInterrupt:
            raise
        except BaseException as e:  # noqa: BLE001 - SystemExit/CancelledError del usuario cuentan como error
            status, message, where = "error", f"{type(e).__name__}: {e}", _where(e, slug)
            if isinstance(e, NotImplementedError) and not str(e):
                message = "NotImplementedError: aún no has implementado esta función/clase"
    doc = (test._testMethodDoc or "").strip().split("\n")[0]
    return {
        "type": "result",
        "name": test._testMethodName,
        "doc": doc,
        "status": status,
        "message": _clip(message, MAX_MESSAGE),
        "where": where,
        "stdout": _clip(buf.getvalue(), MAX_STDOUT),
        "ms": round((time.perf_counter() - t0) * 1000, 1),
    }


async def arun_problem(slug: str, target: str = "problems", emit=None) -> dict:
    """Ejecuta los tests de un problema y devuelve el resumen (también emite eventos start/result)."""
    emit = emit or (lambda ev: None)
    os.environ["GYM_TARGET"] = target
    if str(TESTS_DIR) not in sys.path:
        sys.path.insert(0, str(TESTS_DIR))
    pid = slug.split("_", 1)[0]
    for name in [n for n in sys.modules if n.startswith(("test_p", "gym_p"))]:
        del sys.modules[name]
    import _gym  # noqa: PLC0415 - tras tocar sys.path

    module = __import__(f"test_{pid}")
    cases = list(_flatten(unittest.defaultTestLoader.loadTestsFromModule(module)))
    summary = {
        "type": "summary", "slug": slug, "target": target, "total": 0, "passed": 0, "failed": 0,
        "errors": 0, "skipped": 0, "load_error": "", "ok": False, "results": [],
    }
    by_class: dict[type, list] = {}
    for case in cases:
        by_class.setdefault(type(case), []).append(case)

    t0 = time.perf_counter()
    for cls, tests in by_class.items():
        try:
            cls.setUpClass()
        except _gym.GymLoadError as e:
            summary["load_error"] = str(e)
            break
        except unittest.SkipTest as e:
            for t in tests:
                r = {"type": "result", "name": t._testMethodName, "doc": "", "status": "skip",
                     "message": str(e), "where": "", "stdout": "", "ms": 0}
                summary["results"].append(r)
                emit(r)
            continue
        try:
            for t in tests:
                emit({"type": "start", "name": t._testMethodName})
                r = await _run_one(t, slug)
                summary["results"].append(r)
                emit(r)
        finally:
            with contextlib.suppress(Exception):
                cls.tearDownClass()

    for r in summary["results"]:
        summary["total"] += 1
        key = {"pass": "passed", "fail": "failed", "error": "errors", "skip": "skipped"}[r["status"]]
        summary[key] += 1
    summary["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    summary["ok"] = not summary["load_error"] and summary["passed"] > 0 and not summary["failed"] and not summary["errors"]
    emit(summary)
    return summary


def run_problem(slug: str, target: str = "problems", emit=None) -> dict:
    return asyncio.run(arun_problem(slug, target, emit))


def _pretty(ev: dict) -> None:
    if ev["type"] == "result":
        icon = {"pass": "✅", "fail": "❌", "error": "💥", "skip": "⏭️ "}[ev["status"]]
        line = f"  {icon} {ev['name']:<34} {ev['ms']:>8.1f} ms  {ev['doc']}"
        print(line)
        if ev["status"] in ("fail", "error"):
            for ln in ev["message"].splitlines():
                print(f"       {ln}")
            if ev["where"]:
                print(f"       ↳ {ev['where']}")
        if ev["status"] == "skip":
            print(f"       ({ev['message']})")
    elif ev["type"] == "summary":
        if ev["load_error"]:
            print(f"  ⛔ {ev['load_error']}")
        print(f"\n  {ev['passed']} ok · {ev['failed']} fallos · {ev['errors']} errores · {ev['skipped']} omitidos")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("slug", help="p. ej. p01_two_sum")
    ap.add_argument("--target", choices=["problems", "solutions"], default="problems")
    ap.add_argument("--jsonl", action="store_true", help="un evento JSON por línea (lo usa run_gym.py)")
    args = ap.parse_args(argv)
    real_out = sys.stdout

    def emit_json(ev: dict) -> None:
        real_out.write(json.dumps(ev, ensure_ascii=False) + "\n")
        real_out.flush()

    summary = run_problem(args.slug, args.target, emit_json if args.jsonl else _pretty)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
