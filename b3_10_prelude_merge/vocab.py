#!/usr/bin/env python3
"""S0.2 de Exp002: vocabulario recortado para el brazo B y su coste real (alargamiento de las secuencias).

El tokenizador es BPE con byte fallback: un vocabulario recortado es válido si está CERRADO por antecesores de fusión (un token
solo puede formarse si sus dos partes existen) y contiene los 256 bytes y los tokens especiales. Selección (solo sobre la partición
`vocabfit`): frecuencia relativa media entre idiomas (todos pesan igual), añadiendo cada token con sus antecesores; si sobran huecos,
por orden de id del tokenizador original. Coste (sobre `vocabheld`, no usada para elegir): tokens con el vocabulario recortado /
tokens originales, y % de tokens originales que quedan fuera.

    python vocab.py --teacher DIR --corpus DIR --sizes 32768,65536,98304,131072 --out DIR
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

LANGS = ("en", "es", "fr", "de", "zh", "code")


def read_docs(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def merge_parents(merges: list) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for m in merges:
        a, b = m if isinstance(m, list) else m.split(" ")
        out.setdefault(a + b, (a, b))
    return out


def closure(token: str, parents: dict, kept: set) -> list[str]:
    """Antecesores de `token` que faltan en `kept` (incluido él), hijos después de padres."""
    need, stack = [], [token]
    seen = set()
    while stack:
        t = stack.pop()
        if t in kept or t in seen:
            continue
        seen.add(t)
        need.append(t)
        if t in parents:
            stack.extend(parents[t])
    return need[::-1]


def select_vocab(order: list[str], parents: dict, forced: set[str], ranked: list[str], size: int) -> set[str]:
    """order = tokens por id original; forced = obligatorios; ranked = tokens por frecuencia equilibrada."""
    kept: set[str] = set()
    for t in forced:
        kept.update(closure(t, parents, kept))
    if len(kept) > size:
        raise SystemExit(f"los obligatorios ({len(kept)}) no caben en {size}")
    for source in (ranked, order):
        for t in source:
            if len(kept) >= size:
                return kept
            need = closure(t, parents, kept)
            if len(kept) + len(need) <= size:
                kept.update(need)
    return kept


def restricted_tokenizer_json(tj: dict, kept: set[str]) -> tuple[dict, list[int]]:
    """Devuelve el tokenizer.json recortado y la lista `ids_originales[nuevo_id]` (orden original conservado)."""
    model = tj["model"]
    old = sorted((i, t) for t, i in model["vocab"].items() if t in kept)
    new_of = {t: n for n, (_, t) in enumerate(old)}
    out = copy.copy(tj)
    out["model"] = dict(model)
    out["model"]["vocab"] = new_of
    out["model"]["merges"] = [m for m in model["merges"]
                              if (lambda p: p[0] in new_of and p[1] in new_of and p[0] + p[1] in new_of)(m if isinstance(m, list) else m.split(" "))]
    added, old_ids = [], [i for i, _ in old]
    for a in tj["added_tokens"]:
        b = dict(a)
        if a["content"] in new_of:
            b["id"] = new_of[a["content"]]
        else:                                            # añadidos fuera del vocabulario BPE (<pad>): van al final
            b["id"] = len(old_ids)
            old_ids.append(a["id"])
        added.append(b)
    out["added_tokens"] = added
    pp = out.get("post_processor")
    if pp:                                               # ids de especiales en el post-procesador
        s = json.dumps(pp)
        out["post_processor"] = json.loads(s)
        for spec in out["post_processor"].get("special_tokens", {}).values():
            spec["ids"] = [new_of[t] for t in spec["tokens"]]
    return out, old_ids


def main() -> int:
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--sizes", default="32768,65536,98304,131072")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tj = json.loads((Path(a.teacher) / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    order = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    parents = merge_parents(tj["model"]["merges"])
    special = {x["content"] for x in tj["added_tokens"]}
    forced = special | {f"<0x{b:02X}>" for b in range(256)} | {tj["model"].get("unk_token") or "<unk>"}
    tok = Tokenizer.from_file(str(Path(a.teacher) / "tokenizer.json"))

    freq: dict[str, Counter] = {}
    report: dict = {"vocab_total": len(vocab), "langs": {}, "sizes": {}}
    score: Counter = Counter()
    for lang in LANGS:
        c: Counter = Counter()
        for enc in tok.encode_batch(read_docs(Path(a.corpus) / f"{lang}_vocabfit.jsonl"), add_special_tokens=False):
            c.update(enc.ids)
        total = sum(c.values())
        for i, n in c.items():
            score[i] += n / total / len(LANGS)
        freq[lang] = c
        acc, n99, n999 = 0, None, None
        for k, (_, n) in enumerate(c.most_common(), 1):
            acc += n
            if n99 is None and acc >= 0.99 * total:
                n99 = k
            if n999 is None and acc >= 0.999 * total:
                n999 = k
                break
        report["langs"][lang] = {"tokens_vocabfit": total, "distintos": len(c), "tokens_para_99pct": n99, "tokens_para_999pct": n999}
        print(lang, report["langs"][lang], flush=True)
    ranked = [order[i] for i, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))]

    held = {lang: read_docs(Path(a.corpus) / f"{lang}_vocabheld.jsonl") for lang in LANGS}
    base = {lang: [e.ids for e in tok.encode_batch(held[lang], add_special_tokens=False)] for lang in LANGS}
    for size in (int(s) for s in a.sizes.split(",")):
        kept = select_vocab(order, parents, forced, ranked, size)
        rj, old_ids = restricted_tokenizer_json(tj, kept)
        rt = Tokenizer.from_str(json.dumps(rj, ensure_ascii=False))
        kept_ids = set(old_ids)
        res = {"tokens": len(kept), "por_idioma": {}}
        for lang in LANGS:
            enc = rt.encode_batch(held[lang], add_special_tokens=False)
            n_new, n_old = sum(len(e.ids) for e in enc), sum(map(len, base[lang]))
            dropped = sum(1 for ids in base[lang] for i in ids if i not in kept_ids)
            # ida y vuelta: el texto debe reconstruirse igual que con el tokenizador completo
            rt_ok = all(rt.decode(e.ids, skip_special_tokens=False) == tok.decode(b, skip_special_tokens=False) for e, b in zip(enc[:50], base[lang][:50]))
            res["por_idioma"][lang] = {"alargamiento_pct": round(100 * (n_new / n_old - 1), 3), "tokens_fuera_pct": round(100 * dropped / n_old, 3),
                                       "ida_y_vuelta_ok": rt_ok}
        report["sizes"][str(size)] = res
        print(size, {k: v["alargamiento_pct"] for k, v in res["por_idioma"].items()}, flush=True)
        (out / f"keep_ids_{size}.json").write_text(json.dumps(old_ids), encoding="utf-8")
        (out / f"tokenizer_{size}.json").write_text(json.dumps(rj, ensure_ascii=False), encoding="utf-8")
    (out / "vocab_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
