#!/usr/bin/env python3
"""Valida gates.json y, con --measurements, evalúa los gates en orden y escribe el veredicto.

    python3 scripts/eval_gates.py --validate
    python3 scripts/eval_gates.py --measurements artifacts/measurements.json [--out artifacts/gate_verdicts.json] [--gate G0]

`measurements.json` es un diccionario plano clave -> número producido por los harness reales (nunca a mano)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _path  # noqa: F401
from ladder import gates

ap = argparse.ArgumentParser()
ap.add_argument("--gates", default=str(_path.ROOT / "gates.json"))
ap.add_argument("--validate", action="store_true")
ap.add_argument("--measurements")
ap.add_argument("--gate", action="append")
ap.add_argument("--out")
a = ap.parse_args()
doc = gates.load(a.gates)
errs = gates.validate(doc)
for e in errs:
    print("GATES:", e)
if errs:
    sys.exit(1)
print(f"GATES OK ({len(doc['gates'])} gates preregistrados el {doc['preregistered_on']})")
if not a.measurements:
    sys.exit(0)
m = json.loads(Path(a.measurements).read_text(encoding="utf-8"))
verdicts = {}
for gid in a.gate or list(doc["gates"]):
    verdicts[gid] = gates.evaluate(doc, gid, m, verdicts)
    v = verdicts[gid]
    print(f"{gid:>14}: {v['status']:<10} {v.get('decision') or ''} {('faltan: ' + ', '.join(v['missing'])) if v.get('missing') else ''}")
if a.out:
    Path(a.out).write_text(json.dumps(verdicts, ensure_ascii=False, indent=1), encoding="utf-8")
