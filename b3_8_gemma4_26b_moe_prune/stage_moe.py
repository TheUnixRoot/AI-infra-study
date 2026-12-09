#!/usr/bin/env python3
"""Etapa de entradas de la familia `moe_gemma4` (0 EUR, solo lee metadatos del Hub): escribe models/moe26_stage/moe_stage_report.json, que `run.ps1 -Stage` sube y el runner de la H100 exige.

    python stage_moe.py

A diferencia de las familias de Qwen/Gemma E2B, el modelo NO se sube desde casa (48 GiB a ~5 MB/s serian horas): la instancia lo baja del Hub a velocidad de datacenter. Lo que se sube es este informe con
el commit exacto (`hub_sha`) y el tamano + SHA-256 de cada shard, para que el runner verifique que descargo exactamente los mismos bytes. `pass` solo es true si: el repo existe con licencia Apache-2.0 y sin
acceso restringido, su config coincide con la anatomia congelada (30 capas, 128 expertos, top_k 8, hidden 2816, sin PLE), el corpus esta verificado (0 solapes de 32 gramas), `verify_offline.py` dio ALL PASSED y la
version de `transformers` local es la fijada para la instancia.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "models" / "moe26_stage"
DATA = HERE / "data" / "moe_calib"
MODEL = "google/gemma-4-26B-A4B-it"
TRANSFORMERS_PIN = "5.26.0"
EXPECT = {"num_hidden_layers": 30, "num_experts": 128, "top_k_experts": 8, "hidden_size": 2816, "moe_intermediate_size": 704, "hidden_size_per_layer_input": 0, "vocab_size": 262144}


def build() -> dict:
    import numpy as np
    from huggingface_hub import HfApi, hf_hub_download
    errors: list[str] = []
    api = HfApi()
    info = api.model_info(MODEL, files_metadata=True)
    lic = getattr(info.card_data, "license", None) if info.card_data else None
    if lic != "apache-2.0":
        errors.append(f"licencia {lic!r} != apache-2.0")
    if info.gated:
        errors.append("el repo esta restringido (gated)")
    cfg = json.loads(Path(hf_hub_download(MODEL, "config.json", revision=info.sha)).read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    for k, v in EXPECT.items():
        if tc.get(k) != v:
            errors.append(f"config.{k} = {tc.get(k)!r}, esperado {v!r}")
    shards = [{"name": s.rfilename, "size": s.size, "sha256": s.lfs.sha256} for s in info.siblings if s.rfilename.endswith(".safetensors") and s.lfs is not None]
    if not shards:
        errors.append("no hay shards .safetensors con SHA-256 LFS")
    rows = np.load(DATA / "rows.npy", mmap_mode="r")
    ver = json.loads((DATA / "data_verification.json").read_text(encoding="utf-8"))
    if ver.get("rows_with_32gram_overlap") != 0:
        errors.append(f"corpus con solapes: {ver}")
    if rows.shape[1] != 2048:
        errors.append(f"filas de {rows.shape[1]} tokens, esperadas 2048")
    rep_path = HERE / "verify_offline_report.json"
    vr = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
    if vr.get("all_passed") is not True:
        errors.append("verify_offline_report.json no marca all_passed")
    import transformers
    if transformers.__version__ != TRANSFORMERS_PIN:
        errors.append(f"transformers local {transformers.__version__} != {TRANSFORMERS_PIN} (la version fijada en requirements_moe_gemma4.txt)")
    return {"pass": not errors, "errors": errors, "repo": MODEL, "hub_sha": info.sha, "license": lic, "shards": shards, "shards_total_gib": round(sum(s["size"] for s in shards) / 2 ** 30, 2),
            "corpus_rows": int(rows.shape[0]), "corpus_verification": ver, "transformers_pin": TRANSFORMERS_PIN, "expect_config": EXPECT, "verify_offline_all_passed": vr.get("all_passed")}


def main() -> int:
    rep = build()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "moe_stage_report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: rep[k] for k in ("pass", "errors", "hub_sha", "shards_total_gib", "corpus_rows")}))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
