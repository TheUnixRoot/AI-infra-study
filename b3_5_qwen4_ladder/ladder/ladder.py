"""Validación de `artifacts/ablation_ladder.json` (cambio 6): dos carriles idénticos en todos los peldaños + delta Q4.

Estructura:
  {"schema": 1, "rungs": {"<id>": {"model": str, "experts_k": int, "lanes": {
       "analytic":   {"precision": "bf16", "harness": str, "metrics": {...}, "artifact": "ruta/real.json"},
       "generative": {"precision": "fp8",  "engine": "vllm@<digest>", "metrics": {...}, "artifact": "..."},
       "q4_delta":   {"precision": "q4_k_m", "engine": "llama.cpp@<commit>", "metrics": {...}, "artifact": "..."}}}}}
Cada métrica debe enlazar a un artefacto real (AGENTS.md §5.1): nunca se rellenan cifras a mano.
"""
from __future__ import annotations

RUNGS = ["0", "0plus", "1a", "1b", "1c", "2", "3A", "3B", "control_b3_4_lora"]
LANE_PRECISION = {"analytic": "bf16", "generative": "fp8", "q4_delta": "q4_k_m"}


def validate(doc: dict) -> list[str]:
    errs = []
    if doc.get("schema") != 1:
        errs.append("schema debe ser 1")
    for rid, r in doc.get("rungs", {}).items():
        if rid not in RUNGS:
            errs.append(f"peldaño desconocido {rid!r}")
        for lane, spec in r.get("lanes", {}).items():
            want = LANE_PRECISION.get(lane)
            if want is None:
                errs.append(f"{rid}: carril desconocido {lane!r}")
                continue
            if spec.get("precision") != want:
                errs.append(f"{rid}.{lane}: precisión {spec.get('precision')!r} != {want!r} (protocolo unificado)")
            if spec.get("metrics") and not spec.get("artifact"):
                errs.append(f"{rid}.{lane}: métricas sin artefacto")
            if lane in ("generative", "q4_delta") and not spec.get("engine"):
                errs.append(f"{rid}.{lane}: falta el motor fijado (imagen/commit)")
    gen = {rid for rid, r in doc.get("rungs", {}).items() if "generative" in r.get("lanes", {})}
    engines = {r["lanes"]["generative"].get("engine") for rid, r in doc.get("rungs", {}).items() if rid in gen}
    if len(engines) > 1:
        errs.append(f"carril generativo con motores distintos: {sorted(map(str, engines))}")
    return errs
