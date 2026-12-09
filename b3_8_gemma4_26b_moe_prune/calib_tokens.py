#!/usr/bin/env python3
"""Tokens de calibracion/healing para Gemma 4 26B-A4B: guardia de IDs especiales, deduplicado contra un held-out fijo, empaquetado y fuentes abiertas verificadas. 0 EUR.

    python calib_tokens.py check-tokenizer --tokenizer-dir DIR          # ids 2,1,98,100,101,105,106 == los de Gemma 4
    python calib_tokens.py verify-sources                               # existencia de los datasets en el Hub (solo metadatos, sin descargar datos)
    python calib_tokens.py build --tokenizer-dir DIR --jsonl chat.jsonl --text docs.txt --heldout heldout.npy --ctx 2048 --out rows.npy

Mezcla objetivo (en TOKENS, ajustable): web EN 30 %, ES (web/tecnico) 15 %, codigo 20 %, chat 20 %, razonamiento/mates 15 %. Las filas de chat se renderizan con la PLANTILLA REAL del
tokenizador (`apply_chat_template`), no con una cadena a mano. Ninguna fila comparte una ventana de 32 tokens con el held-out (`drop_overlap`). NO descarga corpus por si mismo: en la H100
se alimenta con las fuentes de `SOURCES` (verificadas con `verify-sources`), aqui se prueba con textos locales.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SPECIAL_IDS = {"<eos>": 1, "<bos>": 2, "<|think|>": 98, "<|channel>": 100, "<channel|>": 101, "<|turn>": 105, "<turn|>": 106}
MUST_APPEAR_IN_CHAT = (2, 105, 106)
GRAM = 32
SOURCES = {                                                  # dataset del Hub, config/split, peso objetivo en tokens (los ids se comprueban con `verify-sources`)
    "web_en": {"dataset": "HuggingFaceFW/fineweb-edu", "weight": 0.30},
    "web_es": {"dataset": "HuggingFaceFW/fineweb-2", "config": "spa_Latn", "weight": 0.15},
    "code": {"dataset": "codeparrot/github-code-clean", "weight": 0.20, "note": "filtrar por licencia permisiva"},
    "chat": {"dataset": "HuggingFaceTB/smoltalk", "weight": 0.20},
    "reasoning": {"dataset": "nvidia/OpenMathReasoning", "weight": 0.15},
}


def check_tokenizer(tok_json: Path) -> dict:
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(str(tok_json))
    bad = {s: (i, t.token_to_id(s)) for s, i in SPECIAL_IDS.items() if t.token_to_id(s) != i}
    if bad:
        raise SystemExit(f"IDs especiales distintos de los esperados (token: (esperado, real)): {bad}")
    return {"vocab": t.get_vocab_size(), "special_ids_ok": SPECIAL_IDS}


def _grams(row: np.ndarray, n: int = GRAM) -> set:
    row = np.asarray(row, dtype=np.int64)
    if len(row) < n:
        return set()
    return {hash(row[i:i + n].tobytes()) for i in range(len(row) - n + 1)}


def drop_overlap(rows: np.ndarray, heldout: np.ndarray, n: int = GRAM) -> tuple[np.ndarray, list[int]]:
    """Quita las filas que comparten alguna ventana de `n` tokens con el held-out. Devuelve (filas conservadas, indices descartados)."""
    ref: set = set()
    for r in np.asarray(heldout):
        ref |= _grams(r, n)
    drop = [i for i, r in enumerate(rows) if _grams(r, n) & ref]
    keep = [i for i in range(len(rows)) if i not in set(drop)]
    return np.asarray(rows)[keep], drop


def pack_ids(streams: list[list[int]], ctx: int, bos: int = 2) -> np.ndarray:
    """Empaqueta secuencias de ids en filas de `ctx` tokens; cada fila empieza por <bos> (las secuencias que ya lo llevan no lo duplican)."""
    flat: list[int] = []
    for s in streams:
        flat.extend(s if (s and s[0] == bos) else [bos] + list(s))
    rows = [flat[i:i + ctx] for i in range(0, len(flat) - ctx + 1, ctx)]
    out = np.asarray(rows, dtype=np.int32).reshape(-1, ctx)
    out[:, 0] = bos
    return out


def validate_rows(rows: np.ndarray, vocab: int = 262144) -> dict:
    flat = np.asarray(rows).ravel()
    rep = {"rows": int(rows.shape[0]), "ctx": int(rows.shape[1]) if rows.ndim == 2 else None, "min_id": int(flat.min()), "max_id": int(flat.max()), "bos_at_row_start": float((rows[:, 0] == 2).mean()),
           "special_counts": {s: int((flat == i).sum()) for s, i in SPECIAL_IDS.items()}}
    if rep["min_id"] < 0 or rep["max_id"] >= vocab:
        raise ValueError(f"ids fuera de rango: {rep}")
    if rep["bos_at_row_start"] < 1.0:
        raise ValueError(f"hay filas que no empiezan por <bos>: {rep}")
    return rep


def render_chats(tokenizer_dir: Path, conversations: list[list[dict]]) -> list[list[int]]:
    """Conversaciones [{role, content}, ...] -> ids con la plantilla real del tokenizador. Exige <bos>, <|turn> y <turn|> en cada una (guardia contra plantillas rotas)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    out = []
    for conv in conversations:
        ids = tok.apply_chat_template(conv, tokenize=True, add_generation_prompt=False)
        ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
        missing = [i for i in MUST_APPEAR_IN_CHAT if i not in ids]
        if missing:
            raise ValueError(f"la plantilla no produjo los ids especiales {missing}: {ids[:12]}...")
        out.append(ids)
    return out


def verify_sources() -> dict:
    from huggingface_hub import HfApi
    api, res = HfApi(), {}
    for k, s in SOURCES.items():
        try:
            info = api.dataset_info(s["dataset"])
            res[k] = {"dataset": s["dataset"], "exists": True, "license": getattr(info.card_data, "license", None) if info.card_data else None, "gated": bool(info.gated)}
        except Exception as e:  # noqa: BLE001
            res[k] = {"dataset": s["dataset"], "exists": False, "error": f"{type(e).__name__}"}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-tokenizer")
    c.add_argument("--tokenizer-dir", type=Path, required=True)
    sub.add_parser("verify-sources")
    b = sub.add_parser("build")
    b.add_argument("--tokenizer-dir", type=Path, required=True)
    b.add_argument("--jsonl", type=Path, nargs="*", default=[], help="una conversacion por linea: [{role, content}, ...]")
    b.add_argument("--text", type=Path, nargs="*", default=[], help="texto plano, un documento por linea")
    b.add_argument("--heldout", type=Path, default=None)
    b.add_argument("--ctx", type=int, default=2048)
    b.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "check-tokenizer":
        print(json.dumps(check_tokenizer(a.tokenizer_dir / "tokenizer.json")))
        return 0
    if a.cmd == "verify-sources":
        print(json.dumps(verify_sources(), indent=1))
        return 0
    from tokenizers import Tokenizer
    check_tokenizer(a.tokenizer_dir / "tokenizer.json")
    tk = Tokenizer.from_file(str(a.tokenizer_dir / "tokenizer.json"))
    streams: list[list[int]] = []
    for p in a.jsonl:
        streams += render_chats(a.tokenizer_dir, [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])
    for p in a.text:
        streams += [tk.encode(l, add_special_tokens=False).ids for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = pack_ids(streams, a.ctx)
    dropped = []
    if a.heldout:
        rows, dropped = drop_overlap(rows, np.load(a.heldout))
    rep = validate_rows(rows, tk.get_vocab_size())
    rep["dropped_overlap_rows"] = len(dropped)
    np.save(a.out, rows)
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
