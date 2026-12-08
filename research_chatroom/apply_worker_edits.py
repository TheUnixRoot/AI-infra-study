#!/usr/bin/env python3
"""Aplicador AUDITABLE de las ediciones que devuelve un worker de la API (sin herramientas). 0 EUR.

Formato (las lineas de marca empiezan por `@@@ `; el contenido nunca debe empezar una linea con `@@@ `):

    @@@ EDIT <ruta relativa al repo>
    @@@ OLD
    <texto EXACTO que ya existe en el fichero; debe aparecer UNA sola vez>
    @@@ NEW
    <texto que lo sustituye (puede estar vacio)>
    @@@ END
    @@@ CREATE <ruta nueva>
    <contenido completo>
    @@@ END
    @@@ NOTES
    <texto libre para el profesor>
    @@@ END

Reglas: todo o nada (si UNA edicion no casa exactamente, no se escribe nada); solo rutas bajo `--allow` y nunca bajo `--deny`; un CREATE no pisa ficheros existentes;
las ediciones de un mismo fichero se aplican en orden sobre el resultado de las anteriores. `--dry-run` valida y muestra el resumen sin escribir.
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Edit:
    path: str
    old: str
    new: str


@dataclass
class Parsed:
    edits: list[Edit] = field(default_factory=list)
    creates: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class EditError(Exception):
    pass


def parse(text: str) -> Parsed:
    lines = text.replace("\r\n", "\n").split("\n")
    out, i = Parsed(), 0

    def body(i: int, stop: tuple[str, ...]) -> tuple[list[str], int]:
        buf = []
        while i < len(lines) and not any(lines[i].startswith(s) for s in stop):
            buf.append(lines[i])
            i += 1
        return buf, i

    while i < len(lines):
        ln = lines[i]
        if ln.startswith("@@@ EDIT "):
            path = ln[len("@@@ EDIT "):].strip()
            i += 1
            if i >= len(lines) or lines[i].strip() != "@@@ OLD":
                raise EditError(f"EDIT {path}: falta '@@@ OLD'")
            old, i = body(i + 1, ("@@@ NEW",))
            if i >= len(lines):
                raise EditError(f"EDIT {path}: falta '@@@ NEW'")
            new, i = body(i + 1, ("@@@ END",))
            if i >= len(lines):
                raise EditError(f"EDIT {path}: falta '@@@ END'")
            out.edits.append(Edit(path, "\n".join(old), "\n".join(new)))
            i += 1
        elif ln.startswith("@@@ CREATE "):
            path = ln[len("@@@ CREATE "):].strip()
            buf, i = body(i + 1, ("@@@ END",))
            if i >= len(lines):
                raise EditError(f"CREATE {path}: falta '@@@ END'")
            if path in out.creates:
                raise EditError(f"CREATE {path} repetido")
            out.creates[path] = "\n".join(buf) + "\n"
            i += 1
        elif ln.startswith("@@@ NOTES"):
            buf, i = body(i + 1, ("@@@ END",))
            out.notes.append("\n".join(buf))
            i += 1
        else:
            i += 1
    return out


def check_path(rel: str, allow: list[str], deny: list[str]) -> Path:
    p = (ROOT / rel).resolve()
    try:
        r = p.relative_to(ROOT).as_posix()
    except ValueError as e:
        raise EditError(f"{rel}: fuera del repositorio") from e
    if any(r.startswith(d) for d in deny):
        raise EditError(f"{rel}: ruta PROHIBIDA ({[d for d in deny if r.startswith(d)][0]})")
    if allow and not any(r.startswith(a) for a in allow):
        raise EditError(f"{rel}: fuera de las rutas permitidas {allow}")
    return p


def plan(parsed: Parsed, allow: list[str], deny: list[str]) -> tuple[dict[Path, str], dict[Path, str]]:
    """Devuelve (ficheros editados -> contenido final, ficheros creados -> contenido). Lanza EditError ante cualquier desajuste."""
    changed: dict[Path, str] = {}
    originals: dict[Path, str] = {}
    for e in parsed.edits:
        p = check_path(e.path, allow, deny)
        if not p.exists():
            raise EditError(f"EDIT {e.path}: el fichero no existe")
        cur = changed.get(p)
        if cur is None:
            cur = originals[p] = p.read_text(encoding="utf-8")
        if not e.old.strip():
            raise EditError(f"EDIT {e.path}: OLD vacio")
        n = cur.count(e.old)
        if n != 1:
            raise EditError(f"EDIT {e.path}: el texto OLD aparece {n} veces (debe ser 1). Primeras lineas: {e.old[:120]!r}")
        changed[p] = cur.replace(e.old, e.new, 1)
    created: dict[Path, str] = {}
    for rel, content in parsed.creates.items():
        p = check_path(rel, allow, deny)
        if p.exists():
            raise EditError(f"CREATE {rel}: ya existe (no se pisa)")
        created[p] = content
    plan.originals = originals  # type: ignore[attr-defined]
    return changed, created


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("response", type=Path, help="texto devuelto por el worker")
    ap.add_argument("--allow", nargs="*", default=[], help="prefijos de ruta permitidos (relativos al repo)")
    ap.add_argument("--deny", nargs="*", default=[], help="prefijos de ruta prohibidos")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--diff", action="store_true", help="imprime el diff unificado de las ediciones")
    a = ap.parse_args()
    parsed = parse(a.response.read_text(encoding="utf-8"))
    try:
        changed, created = plan(parsed, a.allow, a.deny)
    except EditError as e:
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
        return 2
    if a.diff:
        for p, new in changed.items():
            old = plan.originals[p]  # type: ignore[attr-defined]
            sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"a/{p.relative_to(ROOT).as_posix()}", f"b/{p.relative_to(ROOT).as_posix()}"))
    if not a.dry_run:
        for p, new in changed.items():
            p.write_text(new, encoding="utf-8", newline="\n")
        for p, content in created.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8", newline="\n")
    print(json.dumps({"ok": True, "dry_run": a.dry_run, "edited": [p.relative_to(ROOT).as_posix() for p in changed], "created": [p.relative_to(ROOT).as_posix() for p in created],
                      "edits": len(parsed.edits), "notes": parsed.notes}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
