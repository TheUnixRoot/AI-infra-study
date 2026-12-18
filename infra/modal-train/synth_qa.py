#!/usr/bin/env python3
"""Sintesis Q&A/CoT con el 35B en vLLM + deduplicacion y filtro de contaminacion (B3.5 PLAN §1, Mes 1.3).

Flujo:
  1. (--prepare-docs, local 0 EUR): extrae documentos planos equilibrados por dominio (sin solapamiento con holdout/eval) -> synth_docs.jsonl.
  2. (--generate, H200 vLLM FP8): genera pares pregunta/respuesta con <think> desde cada documento, reanudable por id -> synth_qa_raw.jsonl.
  3. (--filter, local 0 EUR): parsea, deduplica por sha256 normalizado y elimina cualquier fila con ventanas de 32 palabras o 32 tokens
     compartidas con holdout.jsonl o eval_ids.npy -> synth_qa_clean.jsonl + informe JSON.

  python synth_qa.py --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

DOMAINS = ["CIENCIA", "CODIFICACION", "DEPORTE", "ESCRITURA", "FINANZAS", "LEGAL", "LONGEVIDAD", "NUTRICION"]
_ES_STOP = {"el", "la", "los", "las", "de", "del", "en", "que", "para", "con", "por", "una", "un", "como", "sobre", "entre"}
_EN_STOP = {"the", "and", "of", "in", "to", "that", "is", "for", "with", "as", "on", "are", "this", "from", "by", "an"}

PROMPT_ES = (
    "A partir únicamente del siguiente documento técnico, redacta {n} preguntas complejas y sus respuestas detalladas en español.\n"
    "Incluye razonamiento paso a paso en español cuando proceda. No inventes hechos fuera del texto.\n"
    "Devuelve ÚNICAMENTE una lista JSON válida de objetos {{\"question\": \"...\", \"answer\": \"...\"}}.\n\n"
    "DOCUMENTO ({domain}):\n{text}"
)
PROMPT_EN = (
    "Based solely on the following technical document, write {n} challenging questions and detailed answers in English.\n"
    "Include step-by-step reasoning where appropriate. Do not invent facts outside the text.\n"
    "Return ONLY a valid JSON array of {{\"question\": \"...\", \"answer\": \"...\"}} objects.\n\n"
    "DOCUMENT ({domain}):\n{text}"
)


def normalize_text(s: str) -> str:
    return " ".join(s.lower().split())


def text_sha(s: str) -> str:
    return hashlib.sha256(normalize_text(s).encode("utf-8")).hexdigest()


def word_windows(text: str, w: int = 32) -> set[str]:
    toks = normalize_text(text).split()
    if len(toks) < w:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + w]) for i in range(len(toks) - w + 1)}


def parse_qa_response(raw: str) -> list[dict[str, str]]:
    """Extrae pares {question, answer}, recuperando objetos completos si el array JSON quedó truncado."""
    think = ""
    m_th = re.search(r"<think>(.*?)</think>", raw, re.S)
    body = raw
    if m_th:
        think = m_th.group(1).strip()
        body = raw[m_th.end():].strip()
    elif "</think>" in raw:
        head, body = raw.split("</think>", 1)
        think = head.strip()
        body = body.strip()
    arr = None
    m_arr = re.search(r"\[.*\]", body, re.S)
    if m_arr:
        try:
            cand = json.loads(m_arr.group(0))
            if isinstance(cand, list):
                arr = cand
        except json.JSONDecodeError:
            arr = None
    if arr is None:
        m_start = re.search(r"\[\s*\{", body)
        if not m_start:
            return []
        arr = []
        dec = json.JSONDecoder()
        i = m_start.start() + 1
        while i < len(body):
            while i < len(body) and body[i] in " \r\n\t,":
                i += 1
            if i >= len(body) or body[i] == "]":
                break
            try:
                obj, nxt = dec.raw_decode(body, i)
                arr.append(obj)
                i = nxt
            except json.JSONDecodeError:
                break
    out = []
    for item in arr:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question") or "").strip()
        a = str(item.get("answer") or "").strip()
        if len(q) < 12 or len(a) < 12:
            continue
        if think and "<think>" not in a:
            a = f"<think>\n{think}\n</think>\n{a}"
        out.append({"question": q, "answer": a})
    return out


def load_done_doc_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    done: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    done.add(json.loads(line)["doc_id"])
                except Exception:  # noqa: BLE001
                    continue
    return done


def _norm_lex(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def load_lexicon_ts(path: Path) -> dict[str, dict[str, list[str]]]:
    """Parsea `routing-keywords.ts` del gateway (solo lectura) en un diccionario de terminos normalizados."""
    src_p = path / "src" / "routing-keywords.ts" if path.is_dir() else path
    if not src_p.is_file():
        raise FileNotFoundError(f"No se encuentra routing-keywords.ts en {src_p}")
    lex: dict[str, dict[str, list[str]]] = {}
    cur: str | None = None
    kind: str | None = None
    for line in src_p.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s{2}([A-Z]+): \{", line)
        if m:
            cur = m.group(1)
            lex[cur] = {"strong": [], "weak": []}
            kind = None
            continue
        m = re.match(r"\s{4}(strong|weak): \[", line)
        if m and cur:
            kind = m.group(1)
        if cur and kind:
            lex[cur][kind].extend(_norm_lex(x) for x in re.findall(r'"([^"]+)"', line))
            if "]" in line:
                kind = None
    missing = set(DOMAINS) - set(lex)
    if missing:
        raise ValueError(f"Lexico incompleto, faltan {sorted(missing)}")
    return lex


def classify_domain_score(text: str, lex: dict[str, dict[str, list[str]]], min_score: int = 4, margin: int = 2) -> tuple[str | None, int]:
    t = " " + re.sub(r"[^a-z0-9ñ]+", " ", _norm_lex(text)) + " "
    scores = {
        d: sum(2 for w in v.get("strong", []) if f" {w} " in t) + sum(1 for w in v.get("weak", []) if f" {w} " in t)
        for d, v in lex.items()
    }
    if len(scores) < 2:
        top = max(scores.items(), key=lambda x: x[1], default=(None, 0))
        return (top[0], top[1]) if top[1] >= min_score else (None, 0)
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    if ranked[0][1] >= min_score and ranked[0][1] - ranked[1][1] >= margin:
        return ranked[0][0], ranked[0][1]
    return None, 0


def classify_domain(text: str, lex: dict[str, dict[str, list[str]]], min_score: int = 4, margin: int = 2) -> str | None:
    return classify_domain_score(text, lex, min_score=min_score, margin=margin)[0]


def detect_lang(text: str) -> str:
    words = re.findall(r"[a-záéíóúñ]+", text[:2000].lower())
    es = sum(1 for w in words if w in _ES_STOP) + 2 * sum(text[:1000].count(c) for c in "áéíóúñ¿¡")
    en = sum(1 for w in words if w in _EN_STOP)
    return "es" if es > en else "en"


def _token_windows(ids: list[int], window: int) -> set[bytes]:
    if not ids:
        return set()
    if len(ids) < window:
        return {hashlib.blake2b(repr(ids).encode(), digest_size=12).digest()}
    return {hashlib.blake2b(repr(ids[i:i + window]).encode(), digest_size=12).digest() for i in range(len(ids) - window + 1)}


def build_holdout_index(
    holdout_texts: list[str],
    eval_token_rows: list[list[int]] | None = None,
    tokenizer=None,
    window: int = 32,
) -> tuple[set[str], set[str], set[bytes]]:
    """Indexa sha256, ventanas de palabras y (si hay tokenizer) ventanas de tokens de holdout/eval."""
    hold_shas = {text_sha(t) for t in holdout_texts if t.strip()}
    hw_words: set[str] = set()
    for t in holdout_texts:
        hw_words.update(word_windows(t, window))
    hw_toks: set[bytes] = set()
    if tokenizer is not None:
        for t in holdout_texts:
            hw_toks.update(_token_windows(tokenizer(normalize_text(t), add_special_tokens=False)["input_ids"], window))
        for row in eval_token_rows or []:
            hw_toks.update(_token_windows(list(row), window))
    return hold_shas, hw_words, hw_toks


def _load_holdout_inputs(holdout_path: Path | None, eval_ids_path: Path | None, tokenizer_path: str | None):
    hold_texts: list[str] = []
    if holdout_path and holdout_path.is_file():
        for line in holdout_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            hold_texts.append("\n".join(m["content"] for m in r["messages"]) if "messages" in r else r.get("text", ""))
    eval_rows = None
    if eval_ids_path and eval_ids_path.is_file():
        import numpy as np
        eval_rows = np.load(eval_ids_path).astype(int).tolist()
    tok = None
    if tokenizer_path:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    return hold_texts, eval_rows, tok


def _iter_sep_docs(corpus_path: Path, sep: str = "\x1e", chunk_chars: int = 1 << 22):
    buf = ""
    with open(corpus_path, encoding="utf-8") as fh:
        while True:
            chunk = fh.read(chunk_chars)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(sep)
            buf = parts.pop()
            for part in parts:
                yield part
        if buf:
            yield buf


def prepare_docs(
    corpus_path: Path,
    lex: dict[str, dict[str, list[str]]],
    holdout_texts: list[str] | None = None,
    eval_token_rows: list[list[int]] | None = None,
    tokenizer=None,
    per_domain: int = 120,
    min_chars: int = 500,
    max_chars: int = 4500,
    window: int = 32,
    sep: str = "\x1e",
    min_score: int = 2,
    min_margin: int = 1,
) -> tuple[list[dict], dict]:
    """Extrae documentos planos equilibrados por dominio e idioma desde `ple_corpus.txt`, sin fuga de holdout/eval."""
    hold_shas, hw_words, hw_toks = build_holdout_index(holdout_texts or [], eval_token_rows, tokenizer, window)
    domains = sorted(lex.keys())
    half_en = per_domain // 2
    half_es = per_domain - half_en
    buckets: dict[tuple[str, str], list[tuple[int, dict]]] = defaultdict(list)
    seen_sha: set[str] = set()
    stats = {
        "scanned": 0, "dropped_short": 0, "dropped_json": 0, "dropped_non_prose": 0,
        "dropped_dup": 0, "dropped_contam": 0, "dropped_ambiguous": 0, "selected": 0,
        "by_domain": {d: {"es": 0, "en": 0, "total": 0} for d in domains},
    }

    for raw_doc in _iter_sep_docs(corpus_path, sep=sep):
        stats["scanned"] += 1
        text = raw_doc.strip()
        if len(text) < min_chars:
            stats["dropped_short"] += 1
            continue
        stripped = text.lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            stats["dropped_json"] += 1
            continue
        probe = text[:1000]
        if sum(c.isalpha() for c in probe) / len(probe) < 0.55:
            stats["dropped_non_prose"] += 1
            continue
        doc_text = text[:max_chars]
        h = text_sha(doc_text)
        if h in seen_sha:
            stats["dropped_dup"] += 1
            continue
        dom, sc = classify_domain_score(doc_text, lex, min_score=min_score, margin=min_margin)
        if dom is None:
            stats["dropped_ambiguous"] += 1
            continue
        if h in hold_shas or (word_windows(doc_text, window) & hw_words):
            stats["dropped_contam"] += 1
            continue
        if tokenizer is not None:
            ids = tokenizer(normalize_text(doc_text), add_special_tokens=False)["input_ids"]
            if _token_windows(ids, window) & hw_toks:
                stats["dropped_contam"] += 1
                continue
        seen_sha.add(h)
        lang = detect_lang(doc_text)
        buckets[(dom, lang)].append((sc, {"domain": dom, "lang": lang, "doc_sha256": h, "text": doc_text}))

    docs: list[dict] = []
    for d in domains:
        es_list = [r for _, r in sorted(buckets[(d, "es")], key=lambda x: -x[0])]
        en_list = [r for _, r in sorted(buckets[(d, "en")], key=lambda x: -x[0])]
        take_es = es_list[:half_es]
        take_en = en_list[:half_en]
        rem_es = half_es - len(take_es)
        rem_en = half_en - len(take_en)
        if rem_es > 0:
            take_en = en_list[:half_en + rem_es]
        if rem_en > 0:
            take_es = es_list[:half_es + rem_en]
        chosen = take_es + take_en
        for idx, rec in enumerate(chosen):
            docs.append({"doc_id": f"pledoc:{d.lower()}:{rec['lang']}:{idx:04d}", **rec})
            stats["by_domain"][d][rec["lang"]] += 1
        stats["by_domain"][d]["total"] = len(chosen)
    stats["selected"] = len(docs)
    return docs, stats


def filter_records(
    raw_records: list[dict],
    holdout_texts: list[str],
    eval_token_rows: list[list[int]] | None = None,
    tokenizer=None,
    window: int = 32,
) -> tuple[list[dict], dict]:
    """Deduplica y filtra filas contaminadas (ventanas de 32 palabras y, si hay tokenizer, 32 tokens Qwen4)."""
    _, hw_words, hw_toks = build_holdout_index(holdout_texts, eval_token_rows, tokenizer, window)

    seen_sha: set[str] = set()
    clean: list[dict] = []
    stats = {"input_docs": len(raw_records), "parsed_pairs": 0, "dropped_dup": 0, "dropped_word_contam": 0,
             "dropped_tok_contam": 0, "kept": 0}
    for rec in raw_records:
        pairs = parse_qa_response(rec["raw_text"]) if rec.get("raw_text") else (rec.get("pairs") or [])
        for idx, p in enumerate(pairs):
            stats["parsed_pairs"] += 1
            q, a = p["question"], p["answer"]
            full = f"{q}\n{a}"
            h = text_sha(full)
            if h in seen_sha:
                stats["dropped_dup"] += 1
                continue
            if word_windows(full, window) & hw_words:
                stats["dropped_word_contam"] += 1
                continue
            if tokenizer is not None:
                ids = tokenizer(normalize_text(full), add_special_tokens=False)["input_ids"]
                if _token_windows(ids, window) & hw_toks:
                    stats["dropped_tok_contam"] += 1
                    continue
            seen_sha.add(h)
            clean.append({
                "id": f"synthqa:{rec['doc_id']}:{idx}",
                "domain": rec["domain"],
                "lang": rec["lang"],
                "kind": "qa",
                "source": "qwen4-35b-a3b:synth_qa",
                "doc_sha256": rec.get("doc_sha256"),
                "sha256": h,
                "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            })
            stats["kept"] += 1
    return clean, stats


def generate_vllm(args: argparse.Namespace) -> int:
    from vllm import LLM, SamplingParams

    mp = Path("/vol/data/upload_sha256.json")
    if mp.is_file():
        exp = json.loads(mp.read_text(encoding="utf-8")).get(args.docs.name)
        if exp:
            got = hashlib.sha256(args.docs.read_bytes()).hexdigest()
            if got != exp:
                raise SystemExit(f"SHA256 no coincide para {args.docs}: {got[:12]} != {exp[:12]}")
    docs = [json.loads(x) for x in args.docs.read_text(encoding="utf-8").splitlines() if x.strip()]
    done = load_done_doc_ids(args.out)
    pending = [d for d in docs if d["doc_id"] not in done]
    print(f"[synth_qa] docs={len(docs)} ya_hechos={len(done)} pendientes={len(pending)}", flush=True)
    if not pending:
        return 0

    llm_kw: dict = {
        "model": args.model,
        "quantization": args.quantization,
        "trust_remote_code": True,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
    }
    if args.revision:
        llm_kw["revision"] = args.revision
    try:
        llm = LLM(**llm_kw, limit_mm_per_prompt={"image": 0, "video": 0})
    except (TypeError, ValueError, RuntimeError):
        llm = LLM(**llm_kw)
    sp = SamplingParams(temperature=0.6, top_p=0.95, seed=1234, max_tokens=args.max_tokens)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8", newline="\n") as fh:
        for i0 in range(0, len(pending), args.batch_size):
            if args.deadline_unix and time.time() >= args.deadline_unix:
                print(f"[synth_qa] parada ordenada por presupuesto temporal ({i0}/{len(pending)} completados)", flush=True)
                break
            batch = pending[i0:i0 + args.batch_size]
            convs = []
            for d in batch:
                tmpl = PROMPT_ES if d.get("lang") == "es" else PROMPT_EN
                convs.append([{"role": "user", "content": tmpl.format(n=args.pairs_per_doc, domain=d["domain"], text=d["text"][:4500])}])
            t0 = time.perf_counter()
            outs = llm.chat(convs, sampling_params=sp, chat_template_kwargs={"enable_thinking": True}, use_tqdm=False)
            for d, o in zip(batch, outs):
                raw_text = o.outputs[0].text
                fh.write(json.dumps({
                    "doc_id": d["doc_id"],
                    "domain": d["domain"],
                    "lang": d["lang"],
                    "doc_sha256": d.get("doc_sha256"),
                    "raw_text": raw_text,
                    "pairs": parse_qa_response(raw_text),
                }, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            print(f"[synth_qa] +{len(batch)} ({i0 + len(batch)}/{len(pending)}) {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


def run_prepare_docs(args: argparse.Namespace) -> int:
    lex = load_lexicon_ts(args.gateway)
    hold_texts, eval_rows, tok = _load_holdout_inputs(args.holdout, args.eval_ids, args.tokenizer)
    docs, stats = prepare_docs(
        args.corpus, lex, hold_texts, eval_rows, tok,
        per_domain=args.per_domain, min_chars=args.min_chars, max_chars=args.max_chars,
        window=args.window, min_score=args.min_score, min_margin=args.min_margin,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    return 0


def run_filter(args: argparse.Namespace) -> int:
    raw = [json.loads(x) for x in args.raw.read_text(encoding="utf-8").splitlines() if x.strip()]
    hold_texts, eval_rows, tok = _load_holdout_inputs(args.holdout, args.eval_ids, args.tokenizer)
    clean, stats = filter_records(raw, hold_texts, eval_rows, tok, window=args.window)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for r in clean:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    if args.report:
        args.report.write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    return 0


def selftest() -> int:
    raw = [
        {"doc_id": "d1", "domain": "CIENCIA", "lang": "es", "doc_sha256": "aaa",
         "raw_text": '<think>analisis</think>[{"question": "Que mide el experimento principal del texto?", "answer": "Mide la constante de acoplamiento en vacio."},'
                     '{"question": "Que mide el experimento principal del texto?", "answer": "Mide la constante de acoplamiento en vacio."},'
                     '{"question": "Pregunta contaminada exacta?", "answer": "Esto repite exactamente una frase secreta reservada del holdout completo de prueba."}]'},
        {"doc_id": "d2", "domain": "FINANZAS", "lang": "es", "doc_sha256": "bbb",
         "pairs": [],
         "raw_text": 'razonamiento previo [{"question": "Como se calcula el margen EBITDA ajustado?", "answer": "Dividiendo EBITDA entre ingresos totales."},'
                     '{"question": "Pregunta truncada a mitad", "answer": "Texto incompleto'},
    ]
    hold = ["Esto repite exactamente una frase secreta reservada del holdout completo de prueba."]
    clean, st = filter_records(raw, hold, window=8)
    assert st["parsed_pairs"] == 4, st
    assert st["dropped_dup"] == 1, st
    assert st["dropped_word_contam"] == 1, st
    assert st["kept"] == 2 and "<think>" in clean[0]["messages"][1]["content"], clean
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        p = t / "raw.jsonl"
        p.write_text(json.dumps(raw[0]) + "\n", encoding="utf-8")
        assert load_done_doc_ids(p) == {"d1"}
        # Cobertura de prepare_docs + equilibrio de dominio/idioma + filtro anti-fuga
        lex = {
            "CIENCIA": {"strong": ["termodinamica", "entropia", "thermodynamics", "entropy"], "weak": ["energia", "energy"]},
            "LEGAL": {"strong": ["jurisprudencia", "contrato"], "weak": ["articulo"]},
        }
        corpus = t / "ple_corpus.txt"
        d_json = '{"domain":"CIENCIA","payload":"serialized object that must be skipped"}'
        d_es = "En este tratado de termodinamica clasica se estudia la entropia y la conservacion de la energia en sistemas cerrados y abiertos."
        d_en = "In statistical mechanics and quantum thermodynamics, entropy and energy conservation govern equilibrium states across physical ensembles."
        d_bad = "La jurisprudencia sobre cada contrato y articulo repite exactamente una frase secreta reservada del holdout completo de prueba."
        d_leg = "La jurisprudencia mercantil interpreta el contrato vigente segun el articulo aplicable a obligaciones civiles y mercantiles."
        corpus.write_text("\x1e".join([d_json, d_es, d_en, d_bad, d_leg]), encoding="utf-8")
        docs, dst = prepare_docs(corpus, lex, holdout_texts=hold, per_domain=2, min_chars=40, window=8)
        assert dst["dropped_json"] == 1 and dst["dropped_contam"] == 1, dst
        assert len(docs) == 3, dst
        by_dom = {(r["domain"], r["lang"]) for r in docs}
        assert ("CIENCIA", "es") in by_dom and ("CIENCIA", "en") in by_dom and ("LEGAL", "es") in by_dom
    print("SELFTEST-SYNTH-QA PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--prepare-docs", action="store_true")
    ap.add_argument("--filter", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--corpus", type=Path, default=None)
    ap.add_argument("--gateway", type=Path, default=Path(__file__).resolve().parents[3] / "topology-moe-gateway")
    ap.add_argument("--per-domain", type=int, default=120)
    ap.add_argument("--min-chars", type=int, default=500)
    ap.add_argument("--max-chars", type=int, default=4500)
    ap.add_argument("--min-score", type=int, default=2)
    ap.add_argument("--min-margin", type=int, default=1)
    ap.add_argument("--docs", type=Path, default=Path("/vol/data/synth_docs.jsonl"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--raw", type=Path, default=None)
    ap.add_argument("--holdout", type=Path, default=None)
    ap.add_argument("--eval-ids", type=Path, default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--pairs-per-doc", type=int, default=3)
    ap.add_argument("--quantization", default="fp8")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--deadline-unix", type=float, default=0.0)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.prepare_docs:
        if not a.corpus or not a.out:
            raise SystemExit("--prepare-docs requiere --corpus y --out")
        return run_prepare_docs(a)
    if a.filter:
        if not a.raw or not a.out:
            raise SystemExit("--filter requiere --raw y --out")
        return run_filter(a)
    if not a.model:
        raise SystemExit("--model requerido")
    if a.out is None:
        a.out = Path(os.environ.get("JOB_DIR", ".")) / "synth_qa_raw.jsonl"
    return generate_vllm(a)


if __name__ == "__main__":
    sys.exit(main())
