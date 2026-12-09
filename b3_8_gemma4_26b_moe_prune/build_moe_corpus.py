#!/usr/bin/env python3
"""Corpus de calibracion + healing para Gemma 4 26B-A4B (tokens, 0 EUR). Reutiliza el corpus ya construido y deduplicado de Gemma E2B (mismo tokenizador de 262.144 tokens: web EN FineWeb-Edu,
codigo permisivo, chat SmolTalk, matematicas OpenMathReasoning; plantilla real de Gemma 4) y le anade el tramo en ESPANOL (HuggingFaceFW/fineweb-2, `spa_Latn`), leido por rangos de parquet.

    python build_moe_corpus.py --out DATA [--rows 3900] [--es-share 0.15] [--heldout-es 16] [--heldout-other 32]

Cada fila tiene exactamente 2048 tokens y EMPIEZA por <bos> (las filas empaquetadas del E2B no lo llevan: sin <bos> el primer token se comporta distinto y ensucia las estadisticas del router).
`rows.npy` = filas de entrenamiento seguidas de las filas held-out (las ultimas `heldout-*`); `heldout_ids.npy` repite solo las held-out. Garantia: ninguna fila de entrenamiento comparte una ventana de
32 tokens con el held-out (`data_verification.json`: `rows_with_32gram_overlap` = 0; el spanish held-out sale de un parquet DISTINTO del de entrenamiento). Mezcla y licencias en `data_manifest.json`.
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
import calib_tokens as T  # noqa: E402

REPO = HERE.parent
E2B_DATA = REPO / "b3_2_gemma4_edge" / "data" / "klqat_gemma4"
TOK = REPO / "b3_2_gemma4_edge" / ".tmp" / "gemma_tok" / "tokenizer.json"
CTX = 2048
ES_REPO = "HuggingFaceFW/fineweb-2"
ES_PREFIX = "data/spa_Latn/train/"


def with_bos(rows: np.ndarray) -> np.ndarray:
    """Filas de 2049 (o mas) tokens -> filas de CTX tokens con <bos> al inicio (se pierde el ultimo token de cada fila)."""
    out = np.asarray(rows[:, :CTX - 1], dtype=np.int32)
    return np.concatenate([np.full((out.shape[0], 1), 2, dtype=np.int32), out], axis=1)


def spanish_rows(n_rows: int, parquet_index: int, tk, seed: int = 7) -> tuple[np.ndarray, str]:
    """Empaqueta documentos del parquet `parquet_index` de fineweb-2 spa_Latn (lectura por row groups, sin bajar el fichero entero) hasta `n_rows` filas de CTX tokens."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem
    files = sorted(f for f in HfApi().list_repo_files(ES_REPO, repo_type="dataset") if f.startswith(ES_PREFIX) and f.endswith(".parquet"))
    path = files[parquet_index]
    fs = HfFileSystem()
    pf = pq.ParquetFile(fs.open(f"datasets/{ES_REPO}/{path}", "rb"))
    flat: list[int] = []
    need = n_rows * (CTX - 1)
    for rg in range(pf.num_row_groups):
        for text in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
            ids = tk.encode(text, add_special_tokens=False).ids
            flat.extend(ids)
            flat.append(1)                                              # <eos> entre documentos
            if len(flat) >= need:
                break
        if len(flat) >= need:
            break
    if len(flat) < need:
        raise SystemExit(f"el parquet {path} no da {n_rows} filas ({len(flat)} tokens de {need})")
    arr = np.asarray(flat[:need], dtype=np.int32).reshape(n_rows, CTX - 1)
    rng = np.random.default_rng(seed)
    arr = arr[rng.permutation(n_rows)]
    return np.concatenate([np.full((n_rows, 1), 2, dtype=np.int32), arr], axis=1), path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=3900, help="filas de entrenamiento (3900 x 2048 = 8,0 M tokens)")
    ap.add_argument("--es-share", type=float, default=0.15)
    ap.add_argument("--heldout-es", type=int, default=16)
    ap.add_argument("--heldout-other", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    T.check_tokenizer(TOK)
    tk = Tokenizer.from_file(str(TOK))
    rng = np.random.default_rng(a.seed)
    n_es = int(round(a.rows * a.es_share))
    n_other = a.rows - n_es
    train_src = np.load(E2B_DATA / "train_ids.npy", mmap_mode="r")
    held_src = np.load(E2B_DATA / "heldout_ids.npy", mmap_mode="r")
    pick = np.sort(rng.choice(train_src.shape[0], n_other, replace=False))
    other = with_bos(np.asarray(train_src[pick]))
    held_other = with_bos(np.asarray(held_src[:a.heldout_other]))
    es_train, f_train = spanish_rows(n_es, 0, tk)
    es_held, f_held = spanish_rows(a.heldout_es, 1, tk, seed=11)
    held = np.concatenate([held_other, es_held])
    train = np.concatenate([other, es_train])
    train, dropped = T.drop_overlap(train, held)
    # segunda comprobacion independiente de la primera: filas de entrenamiento que aun comparten ventanas con el held-out
    again, dropped2 = T.drop_overlap(train, held)
    train = train[rng.permutation(train.shape[0])]
    rows = np.concatenate([train, held])
    rep = T.validate_rows(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "rows.npy", rows)
    np.save(a.out / "heldout_ids.npy", held)
    man = {"schema": 1, "ctx": CTX, "train_rows": int(train.shape[0]), "heldout_rows": int(held.shape[0]), "train_tokens": int(train.size), "seed": a.seed, "bos_first": True,
           "mix_rows": {"web_code_chat_math_from_e2b_corpus": int(n_other), "spanish_fineweb2_spa_Latn": int(n_es)},
           "sources": {"e2b_corpus": {"files": ["train_ids.npy", "heldout_ids.npy"], "origin": "b3_2_gemma4_edge/data/klqat_gemma4 (data_manifest.json: fineweb-edu odc-by, github-code-clean permissive-filtered, smoltalk, OpenMathReasoning cc-by-4.0)"},
                       "spanish": {"repo": ES_REPO, "train_parquet": f_train, "heldout_parquet": f_held, "license": "odc-by"}},
           "dropped_for_overlap": len(dropped), "special_ids_checked": T.SPECIAL_IDS, "stats": rep, "tokenizer_sha256": hashlib.sha256(TOK.read_bytes()).hexdigest(),
           "license_note": "las licencias de los datasets se copiaron de sus tarjetas del Hub al construir: verificar antes de publicar nada derivado"}
    (a.out / "data_manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8", newline="\n")
    (a.out / "data_verification.json").write_text(json.dumps({"rows_with_32gram_overlap": len(dropped2), "gram": T.GRAM, "train_rows": int(train.shape[0]), "heldout_rows": int(held.shape[0])}, indent=1) + "\n",
                                                  encoding="utf-8", newline="\n")
    import ppl_eval                                              # textos comunes de evaluacion (bits por byte): WikiText-2 completo + la mezcla multilingue de las held-out
    (a.out / "eval_wiki.txt").write_bytes(ppl_eval.WIKI.read_bytes())
    if ppl_eval.ensure_mix_text() != a.out / "mix_text.txt":
        (a.out / "mix_text.txt").write_bytes(ppl_eval.ensure_mix_text().read_bytes())
    print(json.dumps({"train_rows": man["train_rows"], "heldout_rows": man["heldout_rows"], "tokens": man["train_tokens"], "dropped": len(dropped), "overlap_after": len(dropped2), "bos_at_row_start": rep["bos_at_row_start"]}))
    return 0 if not dropped2 else 1


if __name__ == "__main__":
    sys.exit(main())
