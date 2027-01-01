#!/usr/bin/env python3
"""B3.11 · E0a: texto natural del relleno N = partición `test` de WikiText-103 (raw), revisión fijada.

Fuente: `Salesforce/wikitext` en Hugging Face (Merity et al., 2016, arXiv:1609.07843). Licencia: CC BY-SA (los metadatos de
la ficha dicen `cc-by-sa-3.0` y `gfdl`; el texto de la ficha enlaza CC BY-SA 4.0). El texto NO se versiona en este repo:
solo se anotan la revisión y los SHA-256 en STATE.md, y los artefactos de E0a guardan normas y márgenes, no texto.

Uso: python fetch_natural.py --out D:/e0a/wikitext103_test.txt
Necesita `huggingface_hub` y `pyarrow`.
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

REPO = "Salesforce/wikitext"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
FILE = "wikitext-103-raw-v1/test-00000-of-00001.parquet"
SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"  # oid LFS en esa revisión
TEXT_SHA256 = "3dbe1b6a8caf5b05c9e3c0ab95c9bbde8dfc9ac3b3709449fe3032c0f21eb882"  # texto resultante (pyarrow, LF)

# WikiText separa con " @-@ ", " @,@ " y " @.@ " los guiones y separadores numéricos; se deshace para que sea texto corrido.
_AT = re.compile(r" @([-,.])@ ")


def to_text(lines) -> str:
    return _AT.sub(r"\1", "".join(lines))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    src = Path(hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION))
    got = sha256(src)
    if got != SHA256:
        raise SystemExit(f"SHA-256 inesperado del parquet: {got}")
    text = to_text(pq.read_table(src, columns=["text"]).column("text").to_pylist())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:  # LF también en Windows: mismo SHA-256 en todas partes
        fh.write(text)
    got = sha256(out)
    print(f"{out}  {len(text)} caracteres  sha256={got}  (fuente {REPO}@{REVISION[:10]}, {FILE})")
    if got != TEXT_SHA256:
        raise SystemExit(f"el texto no coincide con el de referencia ({TEXT_SHA256[:12]}…): anótalo en DEVIATIONS.md")


if __name__ == "__main__":
    main()
