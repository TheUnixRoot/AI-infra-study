"""Política de licencias de `datasets_manifest.json` (cambio 10 del plan; AGENTS.md §5.8).

En los conjuntos que acaban en pesos publicados (ple_corpus, router_cal, healing_train, lora_train) solo entran licencias
permisivas. CC-BY-SA (ShareAlike) y cualquier licencia NC quedan fuera. Los conjuntos de evaluación pueden usar otras
licencias siempre que no se redistribuyan ejemplos (p. ej. GPQA).
"""
from __future__ import annotations

import json
from pathlib import Path

TRAIN_SETS = {"ple_corpus", "router_cal", "healing_train", "lora_train"}
EVAL_SETS = {"eval"}
PERMISSIVE = {"cc0-1.0", "odc-by", "cc-by-4.0", "apache-2.0", "mit", "own",
              "boe-reutilizacion-2024"}  # licencia tipo AEBOE 2024: comercial y obras derivadas, con atribución (PLAN §1)
FORBIDDEN_MARKERS = ("-sa", "-nc", "nc-", "gpl")


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check(doc: dict, strict: bool = False) -> list[str]:
    """Errores de política. strict=True exige además revisión fijada y licencia verificada en los de entrenamiento."""
    errs, ids = [], set()
    for d in doc.get("datasets", []):
        did = d.get("id", "?")
        if did in ids:
            errs.append(f"{did}: duplicado")
        ids.add(did)
        uses = set(d.get("use", []))
        unknown = uses - TRAIN_SETS - EVAL_SETS - {"excluded"}
        if unknown:
            errs.append(f"{did}: uso desconocido {sorted(unknown)}")
        lic = str(d.get("license", "")).lower()
        if not lic:
            errs.append(f"{did}: sin licencia")
        train = uses & TRAIN_SETS
        if train:
            if lic not in PERMISSIVE or any(m in lic for m in FORBIDDEN_MARKERS):
                errs.append(f"{did}: licencia {lic!r} no permitida en {sorted(train)}")
            if d.get("gated") and not d.get("redistribution_ok"):
                errs.append(f"{did}: con acceso restringido y sin redistribution_ok en {sorted(train)}")
            if strict and not d.get("revision"):
                errs.append(f"{did}: revisión sin fijar (--strict)")
            if strict and not d.get("license_verified"):
                errs.append(f"{did}: licencia sin verificar en la revisión fijada (--strict)")
        if "excluded" in uses and train:
            errs.append(f"{did}: marcado como excluded y a la vez en entrenamiento")
    return errs
