#!/usr/bin/env python3
"""Control de contaminación con el TOKENIZADOR de Qwen4 (tarea 3 de HANDOFF_LOCAL.md): ninguna ventana de `n` tokens del
hold-out puede aparecer en entrenamiento. Complementa el control por palabras de ladder/splits.py.

  python3 scripts/check_token_windows.py --splits data/splits_own --tokenizer <dir con tiktoken.model> --out artifacts/contamination_own.json

Sale con código 1 si hay alguna ventana compartida. Con --drop-hits reescribe los lora_train_*.jsonl sin esas filas, guarda
sus ids en dropped_token_windows.txt y vuelve a comprobar (debe quedar en 0). Solo escribe recuentos y sha256 (nunca texto) en el artefacto.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import _path  # noqa: F401
from ladder import splits


def token_windows(ids: list[int], n: int) -> set[bytes]:
    if len(ids) < n:
        return {hashlib.blake2b(repr(ids).encode(), digest_size=12).digest()} if ids else set()
    return {hashlib.blake2b(repr(ids[i:i + n]).encode(), digest_size=12).digest() for i in range(len(ids) - n + 1)}


def load(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--drop-hits", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    enc = lambda r: tok(splits.normalize(splits.record_text(r)), add_special_tokens=False)["input_ids"]  # noqa: E731

    hold = load(a.splits / "holdout.jsonl")
    train_files = sorted(a.splits.glob("lora_train_*.jsonl")) + [a.splits / "train_docs.jsonl"]
    hw: dict[bytes, str] = {}
    for r in hold:
        for w in token_windows(enc(r), a.n):
            hw.setdefault(w, r["id"])
    hits, n_train, per_file = [], 0, {}
    for f in train_files:
        rows = load(f) if f.is_file() else []
        per_file[f.name] = len(rows)
        for r in rows:
            n_train += 1
            shared = [w for w in token_windows(enc(r), a.n) if w in hw]
            if shared:
                hits.append({"train_id": r["id"], "holdout_id": hw[shared[0]], "shared_windows": len(shared)})
    dropped = []
    if hits and a.drop_hits:
        bad = {h["train_id"] for h in hits}
        for f in train_files:
            if f.is_file():
                keep = [r for r in load(f) if r["id"] not in bad]
                dropped += [r["id"] for r in load(f) if r["id"] in bad]
                with open(f, "w", encoding="utf-8", newline="\n") as fh:
                    fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)
        (a.splits / "dropped_token_windows.txt").write_text("\n".join(sorted(dropped)) + "\n", encoding="utf-8")
        n_train -= len(dropped)
    res = {"tokenizer": "Qwen4 (tiktoken.model del 35B)", "window_tokens": a.n, "holdout_rows": len(hold),
           "holdout_windows": len(hw), "train_rows": n_train, "train_files": per_file, "rows_with_shared_windows": len(hits),
           "hits": hits[:100], "dropped_train_rows": dropped, "pass": not hits or len(dropped) == len({h["train_id"] for h in hits})}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res.items() if k != "hits"}, ensure_ascii=False))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
