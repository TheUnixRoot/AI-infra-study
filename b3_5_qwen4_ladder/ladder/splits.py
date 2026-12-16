"""Splits disjuntos por sha256 para la escalera (cambios 8 y §1 del plan).

Registro de entrada (JSONL), un objeto por línea:
  {"id": str, "domain": str, "lang": "es"|"en", "kind": "doc"|"qa"|"cot"|"instr"|"ficha",
   "family": str (opcional; agrupa variantes de la misma pregunta), "source": str (id de datasets_manifest.json),
   "text": str  (documentos planos)  |  "messages": [{"role": ..., "content": ...}, ...]  (pares SFT)}

Reglas:
  * El hold-out se reserva PRIMERO, por grupo (family o, si no hay, sha256 del texto), de forma determinista
    (hash del grupo con semilla, sin RNG) y estratificada por dominio × idioma. `force_holdout` fija familias reservadas
    (las 48 de benchmark-v2).
  * Ningún sha256 del hold-out puede aparecer en entrenamiento; tampoco ventanas de `window` palabras compartidas
    (aproximación por palabras; el agente local repite el control con el tokenizador de Qwen4).
  * Los documentos planos (kind=doc) solo van a ple_corpus / healing_train; lora_train_<d> solo acepta registros con
    `messages` (frontera prompt/respuesta para enmascarar la loss).
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict

PAIR_KINDS = {"qa", "cot", "instr", "ficha"}
DOC_KINDS = {"doc"}
_ws = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _ws.sub(" ", unicodedata.normalize("NFKC", text)).strip().lower()


def record_text(r: dict) -> str:
    if "messages" in r:
        return "\n".join(f"{m['role']}: {m['content']}" for m in r["messages"])
    return r["text"]


def sha256_of(r: dict) -> str:
    return hashlib.sha256(normalize(record_text(r)).encode("utf-8")).hexdigest()


def _unit(key: str, seed: int) -> float:
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)


def windows(text: str, n: int) -> set[str]:
    w = normalize(text).split(" ")
    if len(w) < n:
        return {" ".join(w)} if w and w != [""] else set()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def split(records: list[dict], holdout_frac: float = 0.15, seed: int = 1234, force_holdout: set[str] | None = None,
          window: int = 32) -> dict:
    """Devuelve {"holdout": [...], "train_docs": [...], "train_pairs": {dominio: [...]}, "dropped": [...], "report": {...}}."""
    force_holdout = force_holdout or set()
    for r in records:
        for k in ("id", "domain", "lang", "kind"):
            if k not in r:
                raise ValueError(f"registro sin '{k}': {r.get('id')}")
        if r["kind"] not in PAIR_KINDS | DOC_KINDS:
            raise ValueError(f"kind desconocido: {r['kind']}")
        r["_sha"] = sha256_of(r)
    seen, uniq, dup = set(), [], 0
    for r in records:                                    # deduplicación exacta (texto normalizado)
        if r["_sha"] in seen:
            dup += 1
            continue
        seen.add(r["_sha"])
        uniq.append(r)
    hold, rest = [], []
    for r in uniq:
        group = r.get("family") or r["_sha"]
        strat = f"{r['domain']}|{r['lang']}|{group}"
        if group in force_holdout or (r["kind"] in PAIR_KINDS and _unit(strat, seed) < holdout_frac):
            hold.append(r)
        else:
            rest.append(r)
    hold_sha = {r["_sha"] for r in hold}
    hold_groups = {r.get("family") for r in hold if r.get("family")}
    hold_win = set()
    for r in hold:
        hold_win |= windows(record_text(r), window)
    train_docs, train_pairs, dropped = [], defaultdict(list), []
    for r in rest:
        if r["_sha"] in hold_sha or (r.get("family") and r["family"] in hold_groups):
            dropped.append((r["id"], "sha_or_family_in_holdout"))
            continue
        if hold_win & windows(record_text(r), window):
            dropped.append((r["id"], f"shares_{window}_word_window_with_holdout"))
            continue
        if r["kind"] in DOC_KINDS:
            train_docs.append(r)
        elif "messages" in r:
            train_pairs[r["domain"]].append(r)
        else:
            dropped.append((r["id"], "pair_kind_without_messages"))
    report = {"input": len(records), "duplicates": dup, "holdout": len(hold), "train_docs": len(train_docs),
              "train_pairs": {d: len(v) for d, v in sorted(train_pairs.items())}, "dropped": len(dropped)}
    return {"holdout": hold, "train_docs": train_docs, "train_pairs": dict(train_pairs), "dropped": dropped, "report": report}


def assert_disjoint(holdout: list[dict], *train_sets: list[dict]) -> None:
    hs = {r.get("_sha") or sha256_of(r) for r in holdout}
    for ts in train_sets:
        inter = hs & {r.get("_sha") or sha256_of(r) for r in ts}
        if inter:
            raise AssertionError(f"{len(inter)} sha256 del hold-out en entrenamiento")


def es_mix(own_es_examples: int, public_es_examples: int, en_examples: int, target_es_share: float = 0.5,
           max_epochs_own: int = 3) -> dict:
    """Plan de mezcla ES/EN para lora_train_d con TOPE DURO de épocas sobre los datos propios en ES.

    Orden: los datos propios entran una vez; el hueco hasta el objetivo se cubre con ES público filtrado por dominio; solo si
    aún falta se repiten los propios, hasta `max_epochs_own` (<= 3). Si no llega, se acepta el balance asimétrico resultante
    en vez de sobremuestrear."""
    if not 1 <= max_epochs_own <= 3:
        raise ValueError("el plan fija entre 1 y 3 épocas sobre los datos propios en ES")
    if not 0 < target_es_share < 1:
        raise ValueError("target_es_share debe estar en (0, 1)")
    want = int(round(target_es_share / (1 - target_es_share) * en_examples))
    epochs = 1 if own_es_examples else 0
    public = min(public_es_examples, max(0, want - own_es_examples))
    while own_es_examples and epochs < max_epochs_own and own_es_examples * epochs + public < want:
        epochs += 1
    es_total = own_es_examples * epochs + public
    share = es_total / max(es_total + en_examples, 1)
    return {"own_es_epochs": epochs, "public_es_examples": public, "es_examples": es_total, "en_examples": en_examples,
            "es_share": round(share, 3), "asymmetric": share < target_es_share - 0.02}
