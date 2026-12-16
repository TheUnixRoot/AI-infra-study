#!/usr/bin/env python3
"""Construye los tres conjuntos de la Fase 0 con revisiones fijadas (datasets_manifest.json) y escribe token ids listos para el 35B.

  python scripts/build_ladder_data.py --tokenizer <dir con tiktoken.model> --gateway ../../topology-moe-gateway --out data/ladder

Salidas (data/ no se versiona; report.json se copia a artifacts/):
  eval_ids.npy [N,256] + eval_meta.json   eval_holdout por DOMINIO × IDIOMA (8 × {es,en} × --eval-chunks):
                                          ES = hold-out propio del gateway (splits_own/holdout.jsonl) + Global-MMLU es;
                                          EN = Global-MMLU en (mismas preguntas); DEPORTE/ESCRITURA (sin asignatura en MMLU) =
                                          documentos de fineweb-edu / fineweb-2 filtrados con el léxico del router, RESERVADOS.
  calib_ids.npy [M,512] + calib_meta.json router_cal: 8 dominios + clean_syntax_backbone (--backbone-frac), con trazas <think> en
                                          CIENCIA/CODIFICACION/FINANZAS (OpenR1-Math, OpenCodeReasoning) y pares propios de entrenamiento.
  ple_corpus.txt                          documentos planos para contar n-gramas de la PLE (--ple-tokens).
  report.json                             recuentos, fuentes con revisión y sha256 de cada salida.

Reglas: ningún documento de eval entra en router_cal ni en ple_corpus (sha256 del texto normalizado + ventanas de 32 tokens);
el léxico se lee de src/routing-keywords.ts del gateway (un término vive en un solo dominio).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from ladder import splits

HERE = Path(__file__).resolve().parents[1]
SEP = "\x1e"             # separador de documentos de build_calib_corpus (lo usa extract_ple_v2.tokenize_corpus)
DOMAINS = ["CIENCIA", "CODIFICACION", "DEPORTE", "ESCRITURA", "FINANZAS", "LEGAL", "LONGEVIDAD", "NUTRICION"]
BACKBONE = "clean_syntax_backbone"
MMLU_SUBJECTS = {
    "CIENCIA": ["high_school_biology", "conceptual_physics", "high_school_chemistry", "astronomy", "high_school_physics",
                "college_biology", "college_physics", "college_chemistry"],
    "CODIFICACION": ["college_computer_science", "high_school_computer_science", "machine_learning", "computer_security"],
    "FINANZAS": ["professional_accounting", "high_school_macroeconomics", "high_school_microeconomics", "econometrics"],
    "LEGAL": ["professional_law", "international_law", "jurisprudence"],
    "LONGEVIDAD": ["human_aging", "clinical_knowledge", "professional_medicine", "medical_genetics"],
    "NUTRICION": ["nutrition"],
}
ANS = {"es": "Respuesta", "en": "Answer"}


# ------------------------------------------------------------------ utilidades
def manifest() -> dict[str, dict]:
    m = json.loads((HERE / "datasets_manifest.json").read_text(encoding="utf-8"))
    return {d["id"]: d for d in m["datasets"]}


def rev(man: dict, ds: str) -> str:
    r = man[ds].get("revision")
    if not r or not man[ds].get("license_verified"):
        raise SystemExit(f"{ds}: sin revisión fijada o licencia sin verificar en el manifiesto")
    return r


def norm(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def load_lexicon(gw: Path) -> dict[str, dict[str, list[str]]]:
    src = (gw / "src" / "routing-keywords.ts").read_text(encoding="utf-8")
    lex, cur, kind = {}, None, None
    for line in src.splitlines():
        m = re.match(r"\s{2}([A-Z]+): \{", line)
        if m:
            cur = m.group(1); lex[cur] = {"strong": [], "weak": []}; continue
        m = re.match(r"\s{4}(strong|weak): \[", line)
        if m and cur:
            kind = m.group(1)
        if cur and kind:
            lex[cur][kind] += [norm(x) for x in re.findall(r'"([^"]+)"', line)]
            if "]" in line:
                kind = None
    missing = set(DOMAINS) - set(lex)
    if missing:
        raise SystemExit(f"léxico sin dominios {missing}")
    return lex


def domain_score(text: str, lex: dict) -> dict[str, int]:
    t = " " + re.sub(r"[^a-z0-9ñ]+", " ", norm(text)) + " "
    return {d: sum(2 for w in v["strong"] if f" {w} " in t) + sum(1 for w in v["weak"] if f" {w} " in t) for d, v in lex.items()}


def best_domain(text: str, lex: dict, min_score: int = 4, margin: int = 2) -> str | None:
    s = domain_score(text, lex)
    ranked = sorted(s.items(), key=lambda x: -x[1])
    if ranked[0][1] >= min_score and ranked[0][1] - ranked[1][1] >= margin:
        return ranked[0][0]
    return None


def sha(t: str) -> str:
    return hashlib.sha256(splits.normalize(t).encode("utf-8")).hexdigest()


def stream(ds: str, revision: str, config: str | None = None, split: str = "train"):
    from datasets import load_dataset
    return load_dataset(ds, config, split=split, streaming=True, revision=revision)


# ------------------------------------------------------------------ fuentes
def mmlu(man: dict, lang: str) -> dict[str, list[str]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("CohereLabs/Global-MMLU", f"{lang}/test-00000-of-00001.parquet", repo_type="dataset",
                        revision=rev(man, "CohereLabs/Global-MMLU"))
    df = pd.read_parquet(p).sort_values("sample_id")
    out = defaultdict(list)
    sub2dom = {s: d for d, ss in MMLU_SUBJECTS.items() for s in ss}
    for r in df.itertuples():
        d = sub2dom.get(r.subject)
        if d:
            ans = getattr(r, f"option_{str(r.answer).lower()}", "")
            out[d].append(f"{r.question}\nA) {r.option_a}\nB) {r.option_b}\nC) {r.option_c}\nD) {r.option_d}\n"
                          f"{ANS[lang]}: {r.answer}) {ans}")
    return out


def lexicon_docs(man, lex, ds, config, want: dict[str, int], max_scan: int, field="text", min_chars=400) -> dict[str, list[str]]:
    """Documentos de `ds` cuyo dominio por léxico es inequívoco; para hasta `want[d]` documentos por dominio."""
    got = defaultdict(list)
    for i, r in enumerate(stream(ds, rev(man, ds), config)):
        if i >= max_scan or all(len(got[d]) >= n for d, n in want.items()):
            break
        t = r.get(field) or ""
        if len(t) < min_chars:
            continue
        d = best_domain(t[:6000], lex)
        if d in want and len(got[d]) < want[d]:
            got[d].append(t[:6000])
    return got


def plain_docs(man, ds, config, n_chars: int, field="text", min_chars=300, skip: set[str] = frozenset()) -> list[str]:
    out, tot = [], 0
    for r in stream(ds, rev(man, ds), config):
        t = r.get(field) or ""
        if len(t) < min_chars or sha(t) in skip:
            continue
        out.append(t); tot += len(t)
        if tot >= n_chars:
            break
    return out


def think_pairs(man, ds, n: int, fmt, config=None, split="train", max_scan=200_000) -> list[str]:
    out = []
    for i, r in enumerate(stream(ds, rev(man, ds), config, split)):
        if i >= max_scan:
            break
        t = fmt(r)
        if t:
            out.append(t)
        if len(out) >= n:
            break
    return out


def own_text(r: dict) -> str:
    return "\n".join(m["content"] for m in r["messages"]) if "messages" in r else r["text"]


# ------------------------------------------------------------------ tokenización
def chunks_from(texts: list[str], tok, eos: int, seq: int, n: int) -> list[list[int]]:
    ids: list[int] = []
    out = []
    for t in texts:
        ids += tok(t, add_special_tokens=False)["input_ids"] + [eos]
        while len(ids) >= seq and len(out) < n:
            out.append(ids[:seq]); ids = ids[seq:]
        if len(out) >= n:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--gateway", type=Path, default=HERE.parents[1] / "topology-moe-gateway")
    ap.add_argument("--splits", type=Path, default=HERE / "data" / "splits_own")
    ap.add_argument("--out", type=Path, default=HERE / "data" / "ladder")
    ap.add_argument("--eval-chunks", type=int, default=2, help="trozos de 256 tokens por dominio×idioma")
    ap.add_argument("--calib-chunks", type=int, default=28, help="trozos de 512 tokens por dominio en router_cal")
    ap.add_argument("--backbone-frac", type=float, default=0.15)
    ap.add_argument("--ple-tokens", type=float, default=12e6)
    ap.add_argument("--max-scan", type=int, default=400_000)
    ap.add_argument("--only", choices=["eval", "calib", "ple"], nargs="*")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    eos = 248044
    man, lex = manifest(), load_lexicon(a.gateway)
    a.out.mkdir(parents=True, exist_ok=True)
    rep = {"lexicon_terms": {d: len(v["strong"]) + len(v["weak"]) for d, v in lex.items()}, "sources": {}}
    only = set(a.only or ["eval", "calib", "ple"])
    reserved: set[str] = set()

    hold = [json.loads(x) for x in open(a.splits / "holdout.jsonl", encoding="utf-8")]
    train = [json.loads(x) for f in sorted(a.splits.glob("lora_train_*.jsonl")) for x in open(f, encoding="utf-8")]

    # ---------------- eval_holdout
    ev_rows, ev_meta = [], []
    if "eval" in only or True:      # el conjunto de eval se reconstruye siempre: define qué queda reservado
        mm = {"es": mmlu(man, "es"), "en": mmlu(man, "en")}
        lexd = {"en": lexicon_docs(man, lex, "HuggingFaceFW/fineweb-edu", "sample-10BT", {"DEPORTE": 40, "ESCRITURA": 40}, a.max_scan),
                "es": lexicon_docs(man, lex, "HuggingFaceFW/fineweb-2", "spa_Latn", {"DEPORTE": 40, "ESCRITURA": 40}, a.max_scan)}
        own_es = defaultdict(list)
        for r in hold:
            if r["lang"] == "es":
                own_es[r["domain"]].append(own_text(r))
        for d in DOMAINS:
            for lang in ("es", "en"):
                texts = (own_es[d] if lang == "es" else []) + mm[lang].get(d, []) + lexd[lang].get(d, [])
                if d == "ESCRITURA":
                    texts = [own_text(r) for r in hold if r["domain"] == "ESCRITURA" and r["lang"] == lang] + texts
                ch = chunks_from(texts, tok, eos, 256, a.eval_chunks)
                for t in texts:
                    reserved.add(sha(t))
                for c in ch:
                    ev_rows.append(c); ev_meta.append({"domain": d, "lang": lang})
                rep.setdefault("eval_chunks", {})[f"{d}.{lang}"] = len(ch)
        np.save(a.out / "eval_ids.npy", np.asarray(ev_rows, np.int32))
        (a.out / "eval_meta.json").write_text(json.dumps({"seq": 256, "chunks": ev_meta}, ensure_ascii=False), encoding="utf-8")
        rep["sources"]["eval"] = {"CohereLabs/Global-MMLU": rev(man, "CohereLabs/Global-MMLU"),
                                  "HuggingFaceFW/fineweb-edu": rev(man, "HuggingFaceFW/fineweb-edu"),
                                  "HuggingFaceFW/fineweb-2": rev(man, "HuggingFaceFW/fineweb-2"), "own": "splits_own/holdout.jsonl"}
    ev_windows = set()
    for row in ev_rows:
        for i in range(0, len(row) - 31, 8):
            ev_windows.add(tuple(row[i:i + 32]))

    def clean(texts: list[str]) -> list[str]:
        return [t for t in texts if sha(t) not in reserved]

    # ---------------- router_cal
    if "calib" in only:
        per = defaultdict(list)
        for r in train:
            per[r["domain"]].append(own_text(r))
        per["CIENCIA"] += think_pairs(man, "open-r1/OpenR1-Math-220k", 300, lambda r: (
            f"{r['problem']}\n<think>\n{(r.get('generations') or [''])[0][:6000]}\n</think>\n{r.get('answer', '')}" if r.get("problem") else None))
        per["CODIFICACION"] += think_pairs(man, "nvidia/OpenCodeReasoning", 300, lambda r: (
            f"{r['input']}\n<think>\n{(r.get('output') or '')[:6000]}\n</think>" if r.get("input") else None),
            config="split_0", split="split_0")
        per["FINANZAS"] += [t for t in think_pairs(man, "open-r1/OpenR1-Math-220k", 3000, lambda r: (
            f"{r['problem']}\n<think>\n{(r.get('generations') or [''])[0][:6000]}\n</think>\n{r.get('answer', '')}"
            if r.get("problem") and best_domain(r["problem"], lex, 2, 1) == "FINANZAS" else None))][:150]
        pub = lexicon_docs(man, lex, "HuggingFaceFW/fineweb-edu", "sample-10BT", {d: 120 for d in DOMAINS}, a.max_scan)
        for d in DOMAINS:
            per[d] += pub.get(d, [])
        rows, meta = [], []
        for d in DOMAINS:
            texts = clean(per[d])
            ch = [c for c in chunks_from(texts, tok, eos, 512, a.calib_chunks * 3)
                  if not any(tuple(c[i:i + 32]) in ev_windows for i in range(0, 481, 8))][:a.calib_chunks]
            rows += ch; meta += [{"domain": d} for _ in ch]
            rep.setdefault("calib_chunks", {})[d] = len(ch)
        n_bb = int(round(a.backbone_frac / (1 - a.backbone_frac) * len(rows)))
        bb = clean(plain_docs(man, "HuggingFaceFW/fineweb-edu", "sample-10BT", n_bb * 2600, skip=reserved)[:4000]) + \
            clean(plain_docs(man, "HuggingFaceFW/fineweb-2", "spa_Latn", n_bb * 2600, skip=reserved)[:4000])
        ch = chunks_from(bb, tok, eos, 512, n_bb)
        rows += ch; meta += [{"domain": BACKBONE} for _ in ch]
        rep["calib_chunks"][BACKBONE] = len(ch)
        np.save(a.out / "calib_ids.npy", np.asarray(rows, np.int32))
        (a.out / "calib_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        rep["sources"]["calib"] = {k: rev(man, k) for k in ("open-r1/OpenR1-Math-220k", "nvidia/OpenCodeReasoning",
                                                             "HuggingFaceFW/fineweb-edu", "HuggingFaceFW/fineweb-2")}

    # ---------------- ple_corpus
    if "ple" in only:
        budget = a.ple_tokens * 3.8          # ~3,8 caracteres por token en ES/EN con el tokenizador de Qwen4
        # peS2o y financial-reports-sec usan scripts de carga que `datasets` 5 ya no ejecuta: fuera esta noche (se anota en el
        # informe); su hueco lo cubre finepdfs ES/EN (documentos largos, misma licencia ODC-By).
        shares = [("HuggingFaceFW/fineweb-2", "spa_Latn", 0.34), ("HuggingFaceFW/fineweb-edu", "sample-10BT", 0.34),
                  ("HuggingFaceFW/finepdfs", "spa_Latn", 0.16), ("HuggingFaceFW/finepdfs", "eng_Latn", 0.16)]
        rep["ple_skipped"] = ["allenai/peS2o (script de carga)", "JanosAudran/financial-reports-sec (script de carga)"]
        own_docs = [own_text(r) for r in train]
        for f in ("domain-blocks/blocks.json", "domain-facts/facts.json"):
            own_docs.append(json.dumps(json.loads((a.gateway / "data" / f).read_text(encoding="utf-8")), ensure_ascii=False))
        for f in sorted((a.gateway / "data" / "subdomain-facts").rglob("*.json*")):
            own_docs.append(f.read_text(encoding="utf-8"))
        tot = 0
        with open(a.out / "ple_corpus.txt", "w", encoding="utf-8", newline="\n") as fh:
            for t in clean(own_docs):
                fh.write(t.replace(SEP, " ") + SEP); tot += len(t)
            rep.setdefault("ple_chars", {})["own"] = tot
            for ds, cfg, share in shares:
                docs = clean(plain_docs(man, ds, cfg, int(budget * share), field="text", skip=reserved))
                n = 0
                for t in docs:
                    fh.write(t.replace(SEP, " ") + SEP); n += len(t)
                rep["ple_chars"][f"{ds}:{cfg}"] = n
        rep["sources"]["ple"] = {ds: rev(man, ds) for ds, _, _ in shares}

    for f in sorted(a.out.iterdir()):
        if f.is_file() and f.name != "report.json":
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 24), b""):
                    h.update(b)
            rep.setdefault("sha256", {})[f.name] = h.hexdigest()
    (a.out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "sha256"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
