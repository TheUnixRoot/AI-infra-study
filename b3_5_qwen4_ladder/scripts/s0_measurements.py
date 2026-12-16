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


def main() -> int:
    out = ART / "measurements.json"
    meas = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    for engine in ("vllm", "sglang"):
        f = ART / f"s0_probe_{engine}.json"
        if f.is_file():
            new = from_probe(engine, json.loads(f.read_text(encoding="utf-8")))
            meas.update(new)
            print(engine, new)
    out.write_text(json.dumps(dict(sorted(meas.items())), indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
