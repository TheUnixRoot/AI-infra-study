#!/usr/bin/env python3
"""Post-filtro de los DATA de Gemma: elimina de `train_ids.npy` las filas que comparten una ventana de 32 tokens con held-out/OOD y deja el hecho en el manifiesto.

El constructor (`klqat_data.py`, compartido con Qwen y NO modificado) deduplica por documento, pero una cabecera de codigo repetida (p. ej. `using System;...`, la
licencia de .NET) puede cruzar el limite entre documentos al empaquetar y dar una ventana de 32 tokens identica en train y held-out. Con los DATA de Qwen salieron
0 filas; con los de Gemma, 5 de 13.664 (todas de codigo, todas boilerplate). Se mantiene la garantia estricta (0 solapes) quitando esas filas:

    python drop_overlap_rows.py --data data/klqat_gemma4            # imprime y aplica
    python gemma4_data.py verify-disjoint --data data/klqat_gemma4  # debe dar rows_with_32gram_overlap = 0

Idempotente: si ya no hay solapes no cambia nada. Registra en data_manifest.json los indices originales eliminados y recalcula conteos y sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "b3_1_hadamard_bonsai" / "artifacts" / "qat_handoff_2b_4b"))

from klqat_paths import ensure_paths  # noqa: E402

ensure_paths()
import klqat_data as D  # noqa: E402


def overlapping_rows(train: np.ndarray, refs: list[np.ndarray], gram: int = D.GRAM_BIG) -> list[int]:
    idx = np.unique(np.concatenate([D.ngram_hashes(r, gram) for rows in refs for r in rows]))
    hs = [D.ngram_hashes(r, gram) for r in train]                       # un solo np.isin sobre todos los hashes (antes: uno por fila, ~10 min)
    owner = np.repeat(np.arange(len(hs)), [h.size for h in hs])
    hit = np.isin(np.concatenate(hs), idx)
    return sorted(int(i) for i in np.unique(owner[hit]))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    d = a.data
    train = np.load(d / "train_ids.npy")
    refs = [np.load(d / f"{n}_ids.npy").astype(np.int64) for n in ("heldout", "ood")]
    bad = overlapping_rows(train.astype(np.int64), refs)
    print(json.dumps({"train_rows": int(train.shape[0]), "overlapping_rows": bad}))
    if not bad or a.dry_run:
        return 0
    meta = json.loads((d / "train_meta.json").read_text(encoding="utf-8"))
    doms = meta["domains"]
    keep = np.ones(train.shape[0], dtype=bool)
    keep[bad] = False
    dropped = [{"row": int(i), "domain": doms[i]} for i in bad]
    np.save(d / "train_ids.npy", train[keep].astype(np.int32))
    meta["domains"] = [x for x, k in zip(doms, keep) if k]
    (d / "train_meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8", newline="\n")
    man = json.loads((d / "data_manifest.json").read_text(encoding="utf-8"))
    man["counts"]["train_rows"] = int(keep.sum())
    man["counts"]["train_tokens"] = int(keep.sum()) * int(train.shape[1])
    man["files_sha256"]["train_ids.npy"] = sha256_file(d / "train_ids.npy")
    man["post_filter"] = {"script": "drop_overlap_rows.py", "reason": "train rows sharing a 32-token window with held-out/OOD (boilerplate code headers crossing document boundaries)",
                          "dropped_original_row_indices": dropped}
    (d / "data_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"dropped": dropped, "train_rows_now": int(keep.sum())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
