#!/usr/bin/env python
"""Fija `revision` (sha del repo en HF) y comprueba la licencia de la ficha en esa revisión para cada dataset de HF del manifiesto.

- `license_verified` solo pasa a true si la licencia declarada en la ficha (cardData.license) coincide con la del manifiesto.
- Si no coincide, o la ficha no la declara, se deja en false y se anota en `license_check` para revisión manual.
- Las entradas que no son de HF (datos propios, BOE, EUR-Lex…) no se tocan.

  python scripts/pin_manifest.py            # informe sin escribir
  python scripts/pin_manifest.py --write    # escribe datasets_manifest.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

HERE = Path(__file__).resolve().parents[1]
MANIFEST = HERE / "datasets_manifest.json"


def is_hf(ds_id: str) -> bool:
    return "/" in ds_id and ":" not in ds_id and " " not in ds_id


def norm(x) -> list[str]:
    if x is None:
        return []
    if isinstance(x, str):
        x = [x]
    return sorted(str(v).strip().lower() for v in x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    api = HfApi()
    bad = 0
    for d in m["datasets"]:
        if not is_hf(d["id"]):
            continue
        try:
            info = api.dataset_info(d["id"])
        except (GatedRepoError, RepositoryNotFoundError, HfHubHTTPError) as e:
            print(f"[ERR ] {d['id']}: {type(e).__name__}")
            d["license_check"] = f"sin acceso a la ficha: {type(e).__name__}"
            bad += 1
            continue
        card = norm((info.card_data or {}).get("license") if info.card_data else None)
        want = norm(d.get("license"))
        d["revision"] = info.sha
        ok = bool(card) and card == want
        d["license_verified"] = ok
        d["license_check"] = f"ficha@{info.sha[:12]}: {card or 'sin licencia declarada'}"
        bad += 0 if ok else 1
        print(f"[{'OK  ' if ok else 'DIFF'}] {d['id']:<48} {info.sha[:12]} ficha={card} manifiesto={want}")
    if a.write:
        MANIFEST.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"escrito {MANIFEST.name}")
    print(f"{bad} entradas para revisión manual")
    return 0


if __name__ == "__main__":
    sys.exit(main())
