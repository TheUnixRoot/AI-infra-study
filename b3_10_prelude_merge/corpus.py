#!/usr/bin/env python3
"""Corpus multilingüe de Exp002: descarga por la API de filas de HF (gratis, sin clave) con particiones DISJUNTAS por desplazamiento.

Particiones (declaradas antes de medir): vocabfit (elegir el vocabulario de B), vocabheld (medir su cobertura), calib (estadísticas de
fusión/poda), eval (KLD de S1/S3). Idiomas: EN, ES, FR, DE, ZH (Wikipedia 20231101) y code (CodeSearchNet python/java/go).

    python corpus.py --out ../.tmp/exp002/corpus            # reanudable: salta los ficheros ya completos
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows"
LANGS = ("en", "es", "fr", "de", "zh", "code")
# (primer offset, nº de peticiones de 100 filas, paso entre peticiones)
PARTS = {"vocabfit": (10_000, 12, 5_000), "vocabheld": (200_000, 4, 5_000), "calib": (400_000, 2, 5_000), "eval": (600_000, 2, 5_000)}
CODE_LANGS = ("python", "java", "go")


def fetch(dataset: str, config: str, offset: int, length: int = 100) -> list[dict]:
    url = f"{API}?dataset={dataset}&config={config}&split=train&offset={offset}&length={length}"
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            wait = 5 * (attempt + 1) ** 2
            print(f"  reintento {attempt + 1} ({e}); espero {wait} s", flush=True)
            time.sleep(wait)
    raise SystemExit(f"no se pudo descargar {url}")


def docs_for(lang: str, part: str) -> list[str]:
    start, n_req, step = PARTS[part]
    out: list[str] = []
    for k in range(n_req):
        off = start + k * step
        if lang == "code":
            sub = CODE_LANGS[k % len(CODE_LANGS)]
            rows = fetch("code-search-net/code_search_net", sub, off // 2 + k * 100)  # splits de código más pequeños que Wikipedia
            out += [r["whole_func_string"] for r in rows]
        else:
            rows = fetch("wikimedia/wikipedia", f"20231101.{lang}", off)
            out += [r["text"] for r in rows]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default=",".join(PARTS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for part in a.parts.split(","):
        for lang in LANGS:
            f = out / f"{lang}_{part}.jsonl"
            if f.exists():
                continue
            docs = docs_for(lang, part)
            tmp = f.with_suffix(".part")
            tmp.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8", newline="\n")
            tmp.replace(f)
            print(f"{f.name}: {len(docs)} documentos, {sum(map(len, docs)):,} caracteres", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
