#!/usr/bin/env python3
"""Genera los datos del Coding Gym web (campus) a partir de ai_infra_bootcamp/01_coding_gym.

Lo invoca tools/build_site.py tras copiar los ficheros a build_src/. Escribe en
`build_src/ai_infra_bootcamp/01_coding_gym/web/`:

  config.json            versión de Pyodide, umbrales de pistas/solución, fecha de build
  catalog.json           metadatos de los problemas implementados (+ enlaces a documentación oficial)
  runtime.json           gym_runner.py y tests/_gym.py (se ejecutan dentro de Pyodide)
  p/<slug>.json          enunciado HTML, código inicial (starter) y fuente de los tests
  l/<slug>.json          pistas + solución, codificadas en base64 (el navegador solo las pide al desbloquearlas)

La solución NO se publica como fichero suelto: `tools/build_site.py` excluye `99_solutions_locked/` del sitio.
El bloqueo por intentos es una barrera pedagógica, no de seguridad (el sitio es estático).
"""
from __future__ import annotations

import ast
import base64
import datetime as dt
import json
import re
import sys
from pathlib import Path

import markdown

PYODIDE_VERSION = "0.29.5"  # Python 3.13 (igual que el entorno local); fijado para builds reproducibles
RUN_TIMEOUT_S = 40  # tiempo máximo de una validación en el navegador antes de abortar el worker


def _md(text: str) -> str:
    return markdown.markdown(text, extensions=["fenced_code", "tables", "sane_lists"], output_format="html")


def _split_docstring(src: str) -> tuple[str, str]:
    """(docstring, código sin la docstring de módulo)."""
    tree = ast.parse(src)
    first = tree.body[0] if tree.body else None
    if not (isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant)
            and isinstance(first.value.value, str)):
        return "", src
    doc = ast.get_docstring(tree) or ""
    lines = src.split("\n")
    rest = lines[: first.lineno - 1] + ["# Enunciado: ver el panel superior. Implementa lo que falta."] + lines[first.end_lineno:]
    return doc, "\n".join(rest).lstrip("\n")


def _sections(md_text: str) -> dict[str, str]:
    parts = re.split(r"^## +", md_text, flags=re.M)
    out = {}
    for part in parts[1:]:
        head, _, body = part.partition("\n")
        out[head.strip()] = body.strip()
    return out


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")


def build(root: Path, src: Path) -> int:
    gym = root / "ai_infra_bootcamp" / "01_coding_gym"
    sol_dir = root / "ai_infra_bootcamp" / "99_solutions_locked" / "coding"
    out = src / "ai_infra_bootcamp" / "01_coding_gym" / "web"
    if not (gym / "catalog.json").exists():
        print("[gym-web] no hay catalog.json: se omite")
        return 0
    sys.path.insert(0, str(gym))
    import run_gym  # noqa: PLC0415 - para compartir UNLOCK con el CLI

    catalog = json.loads((gym / "catalog.json").read_text(encoding="utf-8"))["problems"]
    published, skipped = [], []
    for p in catalog:
        slug, pid = p["slug"], p["id"]
        stub, test = gym / "problems" / f"{slug}.py", gym / "tests" / f"test_{pid}.py"
        sol, hints = sol_dir / f"{slug}.py", sol_dir / f"{slug}.md"
        if not all(f.exists() for f in (stub, test, sol, hints)):
            skipped.append(pid)
            continue
        doc, starter = _split_docstring(stub.read_text(encoding="utf-8"))
        statement = doc.split("\n", 1)[1].strip() if "\n" in doc else doc  # 1ª línea = "pXX · Título"
        _write(out / "p" / f"{slug}.json", {
            "slug": slug, "id": pid, "statement_html": _md(statement), "starter": starter,
            "test_file": f"test_{pid}.py", "test_src": test.read_text(encoding="utf-8"),
        })
        sec = _sections(hints.read_text(encoding="utf-8"))
        locked = {
            "hints": [_md(sec.get("Hint 1", "")), _md(sec.get("Hint 2", ""))],
            "solution_html": _md(sec.get("Solución", "")),
            "solution_code": sol.read_text(encoding="utf-8"),
        }
        blob = base64.b64encode(json.dumps(locked, ensure_ascii=False).encode("utf-8")).decode("ascii")
        _write(out / "l" / f"{slug}.json", {"v": 1, "b64": blob})
        published.append({k: p[k] for k in ("id", "slug", "title", "block", "topic", "difficulty", "minutes", "complexity", "docs")})

    _write(out / "catalog.json", {"problems": published})
    _write(out / "runtime.json", {
        "gym_runner.py": (gym / "gym_runner.py").read_text(encoding="utf-8"),
        "_gym.py": (gym / "tests" / "_gym.py").read_text(encoding="utf-8"),
    })
    _write(out / "config.json", {
        "pyodide": PYODIDE_VERSION, "unlock": run_gym.UNLOCK, "run_timeout_s": RUN_TIMEOUT_S,
        "built": dt.date.today().isoformat(),
    })
    msg = f"[gym-web] {len(published)} problemas publicados"
    if skipped:
        msg += f" · sin implementar/incompletos: {', '.join(skipped)}"
    print(msg)
    return len(published)


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[1]
    build(here, here / "build_src")
