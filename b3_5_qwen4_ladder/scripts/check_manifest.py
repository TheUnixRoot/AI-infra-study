#!/usr/bin/env python3
"""Comprueba la política de licencias de datasets_manifest.json (cambio 10). --strict además exige revisión fijada y
licencia verificada en todos los conjuntos de entrenamiento (obligatorio antes de descargar o entrenar)."""
from __future__ import annotations

import argparse
import sys

import _path  # noqa: F401
from ladder import manifest

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default=str(_path.ROOT / "datasets_manifest.json"))
ap.add_argument("--strict", action="store_true")
a = ap.parse_args()
errs = manifest.check(manifest.load(a.manifest), strict=a.strict)
for e in errs:
    print("MANIFEST:", e)
print("MANIFEST", "OK" if not errs else f"FALLO ({len(errs)})")
sys.exit(1 if errs else 0)
