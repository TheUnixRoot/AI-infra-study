"""Evaluador de `gates.json` (preregistro de la escalera).

Las mediciones llegan como un diccionario plano `clave -> número` (p. ej. "kl.1b", "macro_qa.ci95_low.1b-0").
Cada gate de tipo `check` es un AND de comprobaciones `lhs op rhs`; `rhs` es un número o {"ref": clave, "mul": factor}.
`for_each` expande "{d}" en las claves. Si falta alguna clave, el gate queda `incomplete` y NO decide nada.
`selection_ple` implementa G-PLE: el mínimo (B_c, tau) cuyo KL de 1a quede a <= tol del mejor, con tope de GB.
"""
from __future__ import annotations

import json
import operator
from pathlib import Path

from .ple_layout import table_size

OPS = {"<=": operator.le, "<": operator.lt, ">=": operator.ge, ">": operator.gt, "==": operator.eq}
TYPES = {"check", "selection_ple"}


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _expand(gate: dict) -> list[dict]:
    items = gate.get("for_each") or [None]
    out = []
    for d in items:
        for c in gate.get("checks", []):
            c2 = json.loads(json.dumps(c))
            if d is not None:
                c2["lhs"] = c2["lhs"].replace("{d}", d)
                if isinstance(c2["rhs"], dict):
                    c2["rhs"]["ref"] = c2["rhs"]["ref"].replace("{d}", d)
            out.append(c2)
    return out


def validate(doc: dict) -> list[str]:
    """Errores de forma del documento (lista vacía = válido)."""
    errs = []
    if doc.get("status") != "preregistered":
        errs.append("status debe ser 'preregistered'")
    gates = doc.get("gates", {})
    if not gates:
        errs.append("no hay gates")
    for gid, g in gates.items():
        t = g.get("type")
        if t not in TYPES:
            errs.append(f"{gid}: tipo desconocido {t!r}")
            continue
        for key in ("when", "rule"):
            if not g.get(key):
                errs.append(f"{gid}: falta '{key}'")
        for r in g.get("requires", []):
            if r not in gates:
                errs.append(f"{gid}: requires {r!r} no existe")
        if t == "check":
            if not g.get("checks"):
                errs.append(f"{gid}: sin checks")
            for k in ("on_pass", "on_fail"):
                if not g.get(k):
                    errs.append(f"{gid}: falta '{k}'")
            for c in _expand(g):
                if c.get("op") not in OPS:
                    errs.append(f"{gid}: op inválido {c.get('op')!r}")
                rhs = c.get("rhs")
                if not (isinstance(rhs, (int, float)) or (isinstance(rhs, dict) and "ref" in rhs)):
                    errs.append(f"{gid}: rhs inválido en {c.get('lhs')}")
                if "{d}" in c.get("lhs", ""):
                    errs.append(f"{gid}: '{{d}}' sin for_each")
        if t == "selection_ple":
            p = g.get("params", {})
            for k in ("bases", "taus", "kl_tolerance_rel", "max_bf16_gb", "key"):
                if k not in p:
                    errs.append(f"{gid}: params.{k} falta")
    return errs


def _rhs(rhs, m: dict, missing: list):
    if isinstance(rhs, (int, float)):
        return float(rhs)
    if rhs["ref"] not in m:
        missing.append(rhs["ref"])
        return None
    return float(m[rhs["ref"]]) * float(rhs.get("mul", 1.0)) + float(rhs.get("add", 0.0))


def evaluate(doc: dict, gid: str, m: dict, prior: dict | None = None) -> dict:
    """Veredicto de un gate. `prior` = veredictos ya emitidos (para `requires`)."""
    g = doc["gates"][gid]
    prior = prior or {}
    for r in g.get("requires", []):
        if not prior.get(r, {}).get("passed"):
            return {"gate": gid, "status": "blocked", "passed": False, "decision": None, "blocked_by": r}
    if g["type"] == "selection_ple":
        return select_ple(gid, g["params"], m)
    missing, rows = [k for k in g.get("required_keys", []) if k not in m], []
    for c in _expand(g):
        lhs = m.get(c["lhs"])
        if lhs is None:
            missing.append(c["lhs"])
        rhs = _rhs(c["rhs"], m, missing)
        ok = None if lhs is None or rhs is None else bool(OPS[c["op"]](float(lhs), rhs))
        rows.append({"lhs": c["lhs"], "value": lhs, "op": c["op"], "rhs": rhs, "ok": ok})
    if missing:
        return {"gate": gid, "status": "incomplete", "passed": False, "decision": None,
                "missing": sorted(set(missing)), "checks": rows}
    passed = all(r["ok"] for r in rows)
    return {"gate": gid, "status": "decided", "passed": passed,
            "decision": g["on_pass"] if passed else g["on_fail"], "checks": rows}


def select_ple(gid: str, p: dict, m: dict) -> dict:
    cands, missing = [], []
    for b in p["bases"]:
        for t in p["taus"]:
            key = p["key"].format(base=b, tau=t)
            if key not in m:
                missing.append(key)
                continue
            size = table_size(b)["bf16_gb"]
            cands.append({"base": b, "tau": t, "kl": float(m[key]), "bf16_gb": size})
    if missing:
        return {"gate": gid, "status": "incomplete", "passed": False, "decision": None, "missing": missing}
    fit = [c for c in cands if c["bf16_gb"] <= p["max_bf16_gb"]]
    best = min(c["kl"] for c in fit)
    ok = [c for c in fit if c["kl"] <= best * (1 + p["kl_tolerance_rel"])]
    win = min(ok, key=lambda c: (c["bf16_gb"], c["kl"], -c["tau"]))
    return {"gate": gid, "status": "decided", "passed": True,
            "decision": f"B_c={win['base']} tau={win['tau']}", "winner": win, "candidates": cands}
