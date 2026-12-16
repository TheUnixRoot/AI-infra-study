#!/usr/bin/env python
"""Traduce los JSON de S0-probe (artifacts/s0_probe_<motor>.json) a claves de artifacts/measurements.json para los gates G-S0-*.

Nunca se escriben a mano: este script es la única vía. Solo se emite una clave si el JSON la midió:
  probe.<m>.ple_compact_loaded   1 si el servidor base llegó a estar listo con la PLE compacta, si no 0
  probe.<m>.<clase>.applied      1 si el veredicto es 'applied', 0 si es 'ignored'/'error'. Si el motor ni siquiera sirve el
                                 modelo base, ningún LoRA se puede aplicar en servido: todas las clases valen 0
  vram.<m>.kv_free_gb            KV libre del log del motor (GiB), sin LoRA

  python scripts/s0_measurements.py           # fusiona en artifacts/measurements.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ART = HERE / "artifacts"


def from_probe(engine: str, r: dict) -> dict[str, float]:
    m: dict[str, float] = {f"probe.{engine}.ple_compact_loaded": 1.0 if r["ple"].get("base_load_ok") else 0.0}
    kv = (r.get("vram", {}).get("base") or {}).get("kv_gib")
    if kv is not None:
        m[f"vram.{engine}.kv_free_gb"] = float(kv)
    if not r["ple"].get("base_load_ok"):
        for cls in ("attn", "exps", "shared", "mlp_gate"):
            m[f"probe.{engine}.{cls}.applied"] = 0.0
    elif (r.get("lora_server") or {}).get("ok"):
        for cls, v in r.get("classes", {}).items():
            if v.get("verdict") in ("applied", "ignored", "error", "applied_but_zero_differs"):
                m[f"probe.{engine}.{cls}.applied"] = 1.0 if v["verdict"] == "applied" else 0.0
    return m


def context(engine: str, r: dict) -> dict:
    """QUÉ modelo corrió la sonda, en qué dtype quedó la tabla PLE (según el log del motor) y qué queda pendiente."""
    is_20b = "20B" in r["model"]
    log_f = ART / f"s0_probe_{engine}_base.log"
    log = log_f.read_text(encoding="utf-8", errors="replace") if log_f.is_file() else ""
    if "Falling back to unquantized PLE embedding" in log:
        ple_dtype = "bf16: vLLM no cuantiza la tabla PLE ('Falling back to unquantized PLE embedding'); ple.kv_proj sí va a FP8"
    else:
        ple_dtype = "no determinado en el log" if log else "sin log del motor"
    ctx = {"model": f"{r['model']}@{r['revision']}",
           "model_rung": "20B (1b)" if is_20b else "9B v3 (sustituto: el 20B de 1b aún no existía)",
           "quantization": r.get("quantization"), "ple_table_dtype": ple_dtype,
           "engram_cpu_offload": "EngramConfig(cpu_offload=True" in log,
           "vision_tower_instantiated": "visual.blocks" in log, "pending": []}
    if not is_20b and r["ple"].get("base_load_ok"):
        ctx["pending"].append("KV-20B: repetir KV libre >= 8 GiB (FP8, L40S) con el 20B de 1b en el primer arranque del carril "
                              "generativo de 1b (PLE de hasta 6,14 GB y 128-144 expertos frente a 48)")
    if ctx["engram_cpu_offload"]:
        ctx["pending"].append("PLE-RAM: confirmar si la tabla PLE vive en RAM del host (EngramConfig cpu_offload=True) o en VRAM")
    if ctx["vision_tower_instantiated"]:
        ctx["pending"].append("VISION: vLLM instancia la torre de visión sin pesos aunque language_model_only=true; probar "
                              "--limit-mm-per-prompt con image/video a 0 en el servido y medir la VRAM recuperada")
    return ctx


def main() -> int:
    out = ART / "measurements.json"
    meas = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    ctxs = {}
    for engine in ("vllm", "sglang"):
        f = ART / f"s0_probe_{engine}.json"
        if f.is_file():
            r = json.loads(f.read_text(encoding="utf-8"))
            new = from_probe(engine, r)
            meas.update(new)
            ctxs[engine] = context(engine, r)
            print(engine, new)
    out.write_text(json.dumps(dict(sorted(meas.items())), indent=1) + "\n", encoding="utf-8", newline="\n")
    (ART / "s0_context.json").write_text(json.dumps(ctxs, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(ctxs, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
