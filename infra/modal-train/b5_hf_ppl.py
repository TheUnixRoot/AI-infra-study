#!/usr/bin/env python3
"""PPL de HF transformers sobre los MISMOS chunks y la MISMA puntuación que `llama-perplexity` (control cruzado de exp-prelude).

llama-perplexity (modo PPL, sin BOS porque el modelo trae add_bos_token=false): chunk i = ids[i*512:(i+1)*512]; evalúa los 512 tokens
y puntúa solo la segunda mitad: las posiciones j = 256..510 predicen ids[j+1] (255 tokens por chunk). Aquí se repite con PyTorch.

    python3 b5_hf_ppl.py --selftest
    PYTHONPATH=/tmp/torchcu python3 b5_hf_ppl.py --model DIR --ids FILE.int32 --chunks 8 --out hf_ppl.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

CTX = 512


def chunk_nll(logits: np.ndarray, ids: np.ndarray) -> tuple[float, int]:
    """NLL (suma) y nº de tokens de UN chunk: logits [CTX, V] (float), ids [CTX]."""
    first = CTX // 2
    lg = logits[first:CTX - 1].astype(np.float64)
    tgt = ids[first + 1:CTX]
    m = lg.max(axis=1, keepdims=True)
    lse = (m[:, 0] + np.log(np.exp(lg - m).sum(axis=1)))
    return float((lse - lg[np.arange(len(tgt)), tgt]).sum()), len(tgt)


def ppl_from(nll: float, n: int) -> float:
    return math.exp(nll / n)


def selftest() -> int:
    rng = np.random.default_rng(0)
    V = 50
    ids = rng.integers(0, V, CTX)
    logits = np.zeros((CTX, V))
    # logits uniformes -> PPL = V exactamente; y se puntuan 255 tokens
    nll, n = chunk_nll(logits, ids)
    assert n == 255 and abs(ppl_from(nll, n) - V) < 1e-9
    # logits que acierta el siguiente token con prob ~1 -> PPL ~ 1
    sharp = np.full((CTX, V), -30.0)
    for j in range(CTX - 1):
        sharp[j, ids[j + 1]] = 30.0
    nll, n = chunk_nll(sharp, ids)
    assert ppl_from(nll, n) < 1.0001
    print("selftest OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--ids")
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    import torch                                       # solo aquí: el selftest no necesita torch
    from transformers import AutoModelForCausalLM

    ids = np.fromfile(a.ids, dtype=np.int32).astype(np.int64)
    # sin device_map: exigiria `accelerate`, que la imagen no trae (incidente 2026-12-21). Se carga en CPU (RAM de sobra) y pasa a la GPU.
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda")
    model.eval()
    nll_tot, n_tot, per = 0.0, 0, []
    with torch.no_grad():
        for c in range(a.chunks):
            chunk = ids[c * CTX:(c + 1) * CTX]
            logits = model(torch.tensor(chunk[None, :], device="cuda")).logits[0].float().cpu().numpy()
            nll, n = chunk_nll(logits, chunk)
            nll_tot += nll
            n_tot += n
            per.append(ppl_from(nll, n))
    res = {"chunks": a.chunks, "tokens_scored": n_tot, "ppl": ppl_from(nll_tot, n_tot), "ppl_per_chunk": per,
           "torch": torch.__version__, "dtype": "bfloat16", "scored": "segunda mitad de cada chunk de 512 (255 tokens), como llama-perplexity"}
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("chunks", "tokens_scored", "ppl")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
