#!/usr/bin/env python3
"""CLI del Coding Gym (35 problemas Infra/SRE sin IA).

  python3 run_gym.py --list                 catálogo con tu estado
  python3 run_gym.py --next                 siguiente problema pendiente (enunciado + docs)
  python3 run_gym.py --show p07             enunciado y documentación de un problema
  python3 run_gym.py --test p07             valida tu código de problems/p07_*.py
  python3 run_gym.py --hint p07             pista (se desbloquea tras 3 intentos fallidos)
  python3 run_gym.py --solution p07         solución (tras pista 2 y 5 fallos; cuenta como "con ayuda")
  python3 run_gym.py --timer 25 [--id p07]  bloque cronometrado; registra los minutos en PROGRESS.md
  python3 run_gym.py --audit [--only p07]   (mantenimiento) soluciones = 100 % ok y stubs = NotImplementedError
  python3 run_gym.py --import-progress f.json   importa el progreso exportado desde el campus web
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import datetime as dt
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BOOT = ROOT.parent
CATALOG = ROOT / "catalog.json"
PROBLEMS = ROOT / "problems"
TESTS = ROOT / "tests"
SOLUTIONS = BOOT / "99_solutions_locked" / "coding"
STATE = BOOT / ".gym_state.json"
PROGRESS = BOOT / "PROGRESS.md"

# Mismos umbrales que el campus web (docs/javascripts/gym.js). Fallos acumulados necesarios:
UNLOCK = {"hint1": 3, "hint2": 4, "solution": 5}
ICON = {"easy": "🟢", "medium": "🟡", "hard": "🔴"}
MD_START, MD_END = "<!-- GYM:START -->", "<!-- GYM:END -->"


# ----------------------------------------------------------------------------- catálogo y estado
def load_catalog() -> list[dict]:
    return json.loads(CATALOG.read_text(encoding="utf-8"))["problems"]


def implemented(p: dict) -> bool:
    return (PROBLEMS / f"{p['slug']}.py").exists() and (TESTS / f"test_{p['id']}.py").exists()


def find(catalog: list[dict], key: str) -> dict:
    k = key.lower().strip()
    if k.isdigit():
        k = f"p{int(k):02d}"
    for p in catalog:
        if k in (p["id"], p["slug"]) or p["slug"].endswith(k):
            return p
    sys.exit(f"No existe el problema '{key}'. Usa --list.")


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"version": 1, "problems": {}, "sessions": []}


def save_state(state: dict) -> None:
    state["updated"] = dt.datetime.now().isoformat(timespec="seconds")
    STATE.write_text(json.dumps(state, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    update_progress_md(state)


def pstate(state: dict, slug: str) -> dict:
    return state["problems"].setdefault(
        slug, {"attempts": 0, "fails": 0, "solved": False, "clean": False, "hints": 0, "peeked": False}
    )


def status_of(s: dict | None) -> str:
    if not s or not s.get("solved"):
        return "⬜ pendiente" if not s or not s.get("attempts") else "🔄 en curso"
    return "✅ sin ayuda" if s.get("clean") else "🟠 con ayuda"


# ----------------------------------------------------------------------------- PROGRESS.md
def update_progress_md(state: dict) -> None:
    if not PROGRESS.exists():
        return
    text = PROGRESS.read_text(encoding="utf-8")
    if MD_START not in text or MD_END not in text:
        return
    catalog = load_catalog()
    solved = [p for p in catalog if state["problems"].get(p["slug"], {}).get("solved")]
    clean = [p for p in solved if state["problems"][p["slug"]].get("clean")]
    a = [p for p in catalog if p["block"] == "A"]
    b = [p for p in catalog if p["block"] == "B"]
    done = lambda grp: sum(1 for p in grp if state["problems"].get(p["slug"], {}).get("solved"))  # noqa: E731
    minutes = sum(s.get("minutes", 0) for s in state.get("sessions", []))
    lines = [
        MD_START,
        f"**Coding Gym:** {len(solved)}/{len(catalog)} resueltos ({len(clean)} sin ayuda) · "
        f"Bloque A {done(a)}/{len(a)} · Bloque B {done(b)}/{len(b)} · "
        f"foco acumulado: {minutes // 60} h {minutes % 60:02d} min en {len(state.get('sessions', []))} sesiones",
        "",
        "| ID | Problema | Nivel | Estado | Intentos |",
        "| :-- | :-- | :-: | :-- | --: |",
    ]
    for p in catalog:
        s = state["problems"].get(p["slug"])
        lines.append(f"| {p['id']} | {p['title']} | {ICON[p['difficulty']]} | {status_of(s)} | {(s or {}).get('attempts', 0)} |")
    lines.append(MD_END)
    new = re.sub(re.escape(MD_START) + r".*?" + re.escape(MD_END), "\n".join(lines).replace("\\", "\\\\"), text, flags=re.S)
    PROGRESS.write_text(new, encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------- ejecución de tests
def run_tests(slug: str, target: str = "problems", timeout: float = 60.0) -> dict:
    cmd = [sys.executable, str(ROOT / "gym_runner.py"), slug, "--target", target, "--jsonl"]
    env = {**__import__("os").environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    events, timed_out, stderr = [], False, ""
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=timeout, env=env)
        out, stderr = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        timed_out = True
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
    for line in out.splitlines():
        with contextlib.suppress(ValueError):
            ev = json.loads(line)
            if isinstance(ev, dict) and "type" in ev:
                events.append(ev)
    summary = next((e for e in reversed(events) if e["type"] == "summary"), None)
    started = [e["name"] for e in events if e["type"] == "start"]
    finished = {e["name"] for e in events if e["type"] == "result"}
    pending = [n for n in started if n not in finished]
    return {"summary": summary, "events": events, "timed_out": timed_out, "running": pending[-1] if pending else "", "stderr": stderr}


def print_run(res: dict, timeout: float) -> None:
    import gym_runner  # noqa: PLC0415

    for e in res["events"]:
        if e["type"] == "result":
            gym_runner._pretty(e)
    s = res["summary"]
    if res["timed_out"]:
        print(f"\n  ⏱  Tiempo excedido ({timeout:.0f} s) en «{res['running'] or 'la carga'}». "
              "Probable bucle infinito o complejidad insuficiente: revisa «Complejidad esperada».")
    elif s:
        gym_runner._pretty(s)
    else:
        print("  ⛔ El runner no devolvió resultados:\n" + res["stderr"][-1500:])


def untouched(summary: dict | None) -> bool:
    return bool(summary) and summary["total"] > 0 and all(
        r["status"] == "error" and r["message"].startswith("NotImplementedError") for r in summary["results"]
    )


# ----------------------------------------------------------------------------- comandos
def statement_of(p: dict) -> str:
    src = (PROBLEMS / f"{p['slug']}.py").read_text(encoding="utf-8")
    return ast.get_docstring(ast.parse(src)) or ""


def show(p: dict) -> None:
    print("=" * 78)
    print(f"{p['id']} · {p['title']}   {ICON[p['difficulty']]} {p['difficulty']} · ~{p['minutes']} min · bloque {p['block']} ({p['topic']})")
    print("=" * 78)
    print(statement_of(p) if implemented(p) else "(problema aún no implementado)")
    print("\nDocumentación oficial (no necesitas Google):")
    for d in p["docs"]:
        print(f"  • {d['title']}: {d['url']}")
    print(f"\nEdita:  ai_infra_bootcamp/01_coding_gym/problems/{p['slug']}.py")
    print(f"Valida: python3 run_gym.py --test {p['id']}")


def cmd_list(catalog: list[dict]) -> None:
    state = load_state()
    block = None
    for p in catalog:
        if p["topic"] != block:
            block = p["topic"]
            print(f"\n[{p['block']}] {block}")
        s = state["problems"].get(p["slug"])
        flag = "" if implemented(p) else "  (sin implementar)"
        print(f"  {p['id']}  {ICON[p['difficulty']]}  {p['title'][:58]:<58} {p['minutes']:>3} min  {status_of(s)}{flag}")
    solved = sum(1 for p in catalog if state["problems"].get(p["slug"], {}).get("solved"))
    print(f"\n{solved}/{len(catalog)} resueltos")


def cmd_next(catalog: list[dict]) -> None:
    state = load_state()
    for p in catalog:
        if implemented(p) and not state["problems"].get(p["slug"], {}).get("solved"):
            show(p)
            return
    print("🎉 No quedan problemas pendientes (o aún no hay más implementados).")


def cmd_test(p: dict, timeout: float) -> int:
    if not implemented(p):
        sys.exit("Este problema aún no está implementado.")
    print(f"▶ {p['id']} · {p['title']}\n")
    res = run_tests(p["slug"], "problems", timeout)
    print_run(res, timeout)
    s = res["summary"]
    state = load_state()
    st = pstate(state, p["slug"])
    ok = bool(s and s["ok"]) and not res["timed_out"]
    if ok:
        if not st["solved"]:
            st.update(solved=True, clean=(st["hints"] == 0 and not st["peeked"]), solved_at=dt.datetime.now().isoformat(timespec="seconds"))
        st["attempts"] += 1
        print("\n🎉 ¡Correcto!" + ("" if st["clean"] else " (marcado «con ayuda»: usaste pista/solución)"))
        save_state(state)
        return 0
    if not (s and (untouched(s) or s["load_error"])):  # un intento real fallido
        st["attempts"] += 1
        st["fails"] += 1
    save_state(state)
    f = st["fails"]
    if f >= UNLOCK["hint1"]:
        print(f"\n💡 Llevas {f} intentos fallidos: tienes pista → python3 run_gym.py --hint {p['id']}")
    else:
        print(f"\nIntentos fallidos: {f}. Con {UNLOCK['hint1']} se desbloquea la pista 1.")
    return 1


def parse_hints(slug: str) -> dict[str, str]:
    md = (SOLUTIONS / f"{slug}.md").read_text(encoding="utf-8")
    parts = re.split(r"^## +", md, flags=re.M)
    return {x.split("\n", 1)[0].strip(): x.split("\n", 1)[1].strip() if "\n" in x else "" for x in parts[1:]}


def cmd_hint(p: dict, force: bool) -> None:
    state = load_state()
    st = pstate(state, p["slug"])
    nxt = st["hints"] + 1
    if nxt > 2:
        print("Ya viste las dos pistas. Siguiente paso: --solution (cuenta como «con ayuda»).")
        return
    need = UNLOCK[f"hint{nxt}"]
    if st["fails"] < need and not force:
        sys.exit(f"La pista {nxt} se desbloquea con {need} intentos fallidos (llevas {st['fails']}). Intenta otra vez con --test.")
    st["hints"] = nxt
    save_state(state)
    print(f"💡 Pista {nxt}:\n\n{parse_hints(p['slug'])[f'Hint {nxt}']}")


def cmd_solution(p: dict, force: bool) -> None:
    state = load_state()
    st = pstate(state, p["slug"])
    if not force and (st["hints"] < 2 or st["fails"] < UNLOCK["solution"]):
        sys.exit(f"La solución exige ver las 2 pistas y {UNLOCK['solution']} intentos fallidos "
                 f"(llevas {st['hints']} pistas y {st['fails']} fallos). Usa --force si de verdad quieres rendirte.")
    st["peeked"] = True
    save_state(state)
    print(f"📖 Solución de {p['id']} (marcado «con ayuda»):\n")
    print(parse_hints(p["slug"]).get("Solución", ""))
    print("\n--- código de referencia ---\n")
    print((SOLUTIONS / f"{p['slug']}.py").read_text(encoding="utf-8"))


def cmd_timer(catalog: list[dict], minutes: int, pid: str | None) -> None:
    state = load_state()
    p = find(catalog, pid) if pid else next(
        (q for q in catalog if implemented(q) and not state["problems"].get(q["slug"], {}).get("solved")), None)
    if p and implemented(p):
        show(p)
    print(f"\n⏱  Bloque de {minutes} min. Ctrl+C para parar (se registra el tiempo real).\n")
    t0 = time.monotonic()
    end = t0 + minutes * 60
    try:
        while (left := end - time.monotonic()) > 0:
            print(f"\r  {int(left) // 60:02d}:{int(left) % 60:02d} restantes ", end="", flush=True)
            time.sleep(1)
        print("\a\n\n⏰ ¡Tiempo! Valida lo que tengas (--test) y anota qué te bloqueó.")
    except KeyboardInterrupt:
        print("\n\nBloque interrumpido.")
    elapsed = max(1, round((time.monotonic() - t0) / 60))
    state.setdefault("sessions", []).append(
        {"date": dt.date.today().isoformat(), "minutes": elapsed, "problem": p["slug"] if p else None})
    save_state(state)
    print(f"Registrados {elapsed} min en PROGRESS.md.")


def cmd_import(path: str) -> None:
    incoming = json.loads(Path(path).read_text(encoding="utf-8"))
    state = load_state()
    merged = 0
    for slug, inc in incoming.get("problems", {}).items():
        cur = pstate(state, slug)
        better = (inc.get("solved") and not cur["solved"]) or inc.get("attempts", 0) > cur["attempts"]
        if better:
            cur.update({k: v for k, v in inc.items() if k in cur or k in ("solved_at", "seconds")})
            merged += 1
    known = {(s["date"], s["minutes"], s.get("problem")) for s in state.get("sessions", [])}
    for s in incoming.get("sessions", []):
        if (s["date"], s["minutes"], s.get("problem")) not in known:
            state.setdefault("sessions", []).append(s)
    save_state(state)
    print(f"Importado: {merged} problemas actualizados. PROGRESS.md regenerado.")


def cmd_audit(catalog: list[dict], only: str | None) -> int:
    targets = [find(catalog, only)] if only else [p for p in catalog if implemented(p)]
    missing = [p["id"] for p in catalog if not implemented(p)] if not only else []
    bad = 0
    print(f"{'ID':<5}{'solución (×3)':<22}{'stub (NotImplementedError)':<30}")
    for p in targets:
        notes = []
        sol_ok = True
        for i in range(3):
            r = run_tests(p["slug"], "solutions", 120)
            s = r["summary"]
            if r["timed_out"] or not s or not s["ok"]:
                sol_ok = False
                detail = "timeout" if r["timed_out"] else (s["load_error"] if s and s["load_error"] else
                         ", ".join(f"{x['name']}: {x['message'].splitlines()[0] if x['message'] else x['status']}"
                                   for x in (s["results"] if s else []) if x["status"] in ("fail", "error"))[:300])
                notes.append(f"solución (pasada {i + 1}): {detail or r['stderr'][-200:]}")
                break
        r = run_tests(p["slug"], "problems", 60)
        s = r["summary"]
        stub_ok = bool(s) and not r["timed_out"] and not s["load_error"] and s["total"] > 0 and all(
            x["status"] == "skip" or (x["status"] == "error" and x["message"].startswith("NotImplementedError"))
            for x in s["results"]) and s["passed"] == 0
        if not stub_ok:
            notes.append("stub: " + ("timeout" if r["timed_out"] else "; ".join(
                f"{x['name']}={x['status']}:{x['message'].splitlines()[0][:70] if x['message'] else ''}"
                for x in (s["results"] if s else []) if not (x["status"] == "error" and x["message"].startswith("NotImplementedError")))[:300]
                if s else r["stderr"][-200:]))
        sol_cell = "ok" if sol_ok else "FALLA"
        stub_cell = "ok" if stub_ok else "FALLA"
        extra = f"  [{s['total']} tests, {s['ms'] if s else 0:.0f} ms stub]" if s else ""
        print(f"{p['id']:<5}{sol_cell:<22}{stub_cell:<30}{extra}")
        for n in notes:
            print(f"      ↳ {n}")
        bad += (not sol_ok) + (not stub_ok)
    if missing:
        print(f"\nPendientes de implementar ({len(missing)}): {', '.join(missing)}")
    print("\nAUDITORÍA " + ("OK" if not bad else f"CON {bad} FALLOS"))
    return 1 if bad else 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--next", action="store_true")
    ap.add_argument("--show", metavar="ID")
    ap.add_argument("--test", metavar="ID")
    ap.add_argument("--hint", metavar="ID")
    ap.add_argument("--solution", metavar="ID")
    ap.add_argument("--timer", metavar="MIN", type=int)
    ap.add_argument("--id", metavar="ID", help="problema para --timer")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--only", metavar="ID", help="limita --audit a un problema")
    ap.add_argument("--import-progress", metavar="FILE")
    ap.add_argument("--force", action="store_true", help="salta el bloqueo de pistas/solución")
    ap.add_argument("--timeout", type=float, default=60.0, help="segundos máximos por problema (--test)")
    a = ap.parse_args()
    catalog = load_catalog()
    if a.list:
        cmd_list(catalog)
    elif a.next:
        cmd_next(catalog)
    elif a.show:
        show(find(catalog, a.show))
    elif a.test:
        return cmd_test(find(catalog, a.test), a.timeout)
    elif a.hint:
        cmd_hint(find(catalog, a.hint), a.force)
    elif a.solution:
        cmd_solution(find(catalog, a.solution), a.force)
    elif a.timer:
        cmd_timer(catalog, a.timer, a.id)
    elif a.audit:
        return cmd_audit(catalog, a.only)
    elif a.import_progress:
        cmd_import(a.import_progress)
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
