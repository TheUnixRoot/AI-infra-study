#!/usr/bin/env python3
"""PPL y BITS POR BYTE (bpb) de uno o varios GGUF (Gemma 4 y Qwen4) con el `llama-perplexity` de llama.cpp b13098 compilado en CONTENEDOR AISLADO (CPU; sin red, repositorio montado en solo lectura). 0 EUR.

    python ppl_eval.py --gguf b3_8_gemma4_26b_moe_prune/models/ref/gemma-4-E4B_q4_0-it.gguf --tag gemma4_e4b_q4_0 [--texts wiki mix] [--chunks-wiki 32] [--chunks-mix 20] [--threads 8]

Dos textos COMUNES a todos los modelos: `wiki` (WikiText-2 test, EN) y `mix` (48 fragmentos del held-out del corpus MoE: web EN, codigo, chat, matematicas y espanol). Protocolo: ctx 512, batch 128, primeros N chunks.
Entre modelos con el MISMO tokenizador (todos los Gemma 4) la PPL es directamente comparable. Entre familias (Gemma vs Qwen4) NO lo es; por eso se calcula bpb = log2(PPL) / (bytes por token del texto con el tokenizador
de ESE modelo; bytes y tokens de `llama-tokenize` sobre el texto completo). Aproximacion declarada: se supone que los tokens puntuados tienen la media de bytes por token del texto (error esperado ~1-2 %).
Las cifras salen de las salidas reales de las herramientas (nada simulado). Escribe artifacts/ppl_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
IMAGE = "ai-infra-study:llama-cuda12.6"
BIN = "/work/b3_8_gemma4_26b_moe_prune/.build/bin_eval"
WIKI = REPO / "b3_1_hadamard_bonsai" / "data" / "wikitext-2-raw" / "wiki.test.raw"
MIX = HERE / "data" / "moe_calib" / "mix_text.txt"
TOK = REPO / "b3_2_gemma4_edge" / ".tmp" / "gemma_tok" / "tokenizer.json"


def ensure_mix_text() -> Path:
    """Texto multilingue comun: los primeros 1.200 caracteres de cada una de las 48 filas held-out (decodificadas, sin tokens especiales)."""
    if MIX.exists():
        return MIX
    import numpy as np
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(TOK))
    rows = np.load(HERE / "data" / "moe_calib" / "heldout_ids.npy")
    parts = []
    for r in rows:
        t = tk.decode(r.tolist(), skip_special_tokens=True).strip()
        parts.append(t[:1200])
    MIX.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    return MIX


def docker(inner: str) -> str:
    p = subprocess.run(["docker", "run", "--rm", "--network", "none", "--memory", "7g", "-v", f"{REPO}:/work:ro", IMAGE, "bash", "-lc", f"export LD_LIBRARY_PATH={BIN} CUDA_VISIBLE_DEVICES=-1; {inner}"],
                       capture_output=True, text=True, errors="replace")
    return p.stdout + p.stderr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--texts", nargs="+", default=["wiki", "mix"], choices=["wiki", "mix"])
    ap.add_argument("--chunks-wiki", type=int, default=32)
    ap.add_argument("--chunks-mix", type=int, default=20)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    g = a.gguf if a.gguf.is_absolute() else REPO / a.gguf
    rel = g.resolve().relative_to(REPO).as_posix()
    texts = {"wiki": (WIKI, a.chunks_wiki), "mix": (ensure_mix_text(), a.chunks_mix)}
    res = {"tag": a.tag, "gguf": g.name, "file_gib": round(g.stat().st_size / 2 ** 30, 2), "ctx": a.ctx, "binary": "llama.cpp b13098 (CPU, contenedor sin red)", "texts": {}}
    for name in a.texts:
        path, chunks = texts[name]
        t0 = time.time()
        rp = path.resolve().relative_to(REPO).as_posix()
        tok = docker(f"{BIN}/llama-tokenize -m /work/{rel} -f /work/{rp} --show-count --log-disable 2>&1 | tail -2")
        mt = re.search(r"Total number of tokens: (\d+)", tok)
        out = docker(f"{BIN}/llama-perplexity -m /work/{rel} -f /work/{rp} -c {a.ctx} -b 128 --chunks {chunks} -t {a.threads} -ngl 0 2>&1 | tr '\\r' '\\n' | grep -E 'Final estimate|error|failed'")
        mp = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", out)
        r = {"chunks": chunks, "bytes": path.stat().st_size, "tokens_total": int(mt.group(1)) if mt else None, "ppl": float(mp.group(1)) if mp else None, "ppl_unc": float(mp.group(2)) if mp else None,
             "seconds": round(time.time() - t0), "log_tail": None if mp else out.strip()[-300:]}
        if mp and mt:
            r["bytes_per_token"] = r["bytes"] / r["tokens_total"]
            r["bpb"] = math.log2(r["ppl"]) / r["bytes_per_token"]
        res["texts"][name] = r
        print(json.dumps({"tag": a.tag, "text": name, **{k: r[k] for k in ("ppl", "ppl_unc", "bpb", "seconds") if k in r}}), flush=True)
    (HERE / "artifacts").mkdir(exist_ok=True)
    (HERE / "artifacts" / f"ppl_{a.tag}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0 if all(v["ppl"] for v in res["texts"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
