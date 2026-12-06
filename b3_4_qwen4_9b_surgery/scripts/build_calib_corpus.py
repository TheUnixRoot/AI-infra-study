#!/usr/bin/env python
"""Build local-only calibration corpora for the Qwen4-9B surgery (Phase 1).

Outputs (all under b3_4_qwen4_9b_surgery/data/):
  router_calib.txt     64 chunks x EXACTLY 512 tokens (32,768 tokens). Chunks separated by '\\x1e'.
  router_calib_ids.npy int32 [64, 512] exact ids obtained by re-encoding the text of router_calib.txt.
  ple_freq_corpus.txt  ~2.0-3.0M tokens of ES/EN docs + code + <think> chat-template prompts ('\\x1e' separated docs).
  corpus_stats.json    token counts per category / language.

Sources: ONLY local files (repo docs/Typst/code) + Python stdlib (PSF) sources. No network, no secrets.
Never reads bin-prism, c3_e4_ext.typ, hidden dirs (.env, .git, caches, room state), models/, out/.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
TMP = ROOT / ".tmp"
DATA = ROOT / "data"
SEP = "\x1e"
CHUNK_TOKENS = 512
N_CHUNKS = 64
SEED = 1234
EOS_PLE = 248044

for _k in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TMP", "TEMP", "TMPDIR"):
    os.environ[_k] = str(TMP / "hf_cache") if _k.startswith("HF") or _k.startswith("HUGGING") else str(TMP)
TOK_DIR = ROOT / "models" / "qwen4_35b_meta"

SKIP_DIRS = {"bin-prism", "node_modules", "__pycache__", "site-packages", "out", "artifacts", "models",
             "data", "site", "build_src", "tests_data", "venv"}
FORBIDDEN_FILES = {"c3_e4_ext.typ"}
CATS = {
    "doc": {".md", ".rst", ".txt"},
    "typst": {".typ"},
    "python": {".py"},
    "native": {".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp", ".c"},
    "shell": {".sh", ".sbatch", ".yaml", ".yml", ".dockerfile"},
}
# token budget per category for ple_freq_corpus (sum ~2.5M)
BUDGET = {"doc": 750_000, "typst": 450_000, "python": 550_000, "native": 150_000, "shell": 100_000,
          "think": 300_000, "stdlib": 200_000}
MAX_CHARS_PER_FILE = 120_000
ES_WORDS = set("el la los las de del que en un una por con para como es se su al lo mÃ¡s pero esto este esta entre sobre "
               "tambiÃ©n cuando donde segÃºn desde hasta capa modelo pesos entrenamiento memoria".split())
EN_WORDS = set("the of and to in is that for with as on this are by from be or an it at which not can when where "
               "layer model weights training memory".split())


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(TOK_DIR), trust_remote_code=True)


def encode(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def lang_of(text: str) -> str:
    w = re.findall(r"[a-zÃ¡Ã©Ã­Ã³ÃºÃ±]+", text.lower()[:20000])
    es = sum(x in ES_WORDS for x in w)
    en = sum(x in EN_WORDS for x in w)
    if es + en < 20:
        return "code"
    return "es" if es > en * 1.15 else "en"


def iter_files(root: Path):
    for r, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
        for n in sorted(files):
            if n.startswith(".") or n in FORBIDDEN_FILES:
                continue
            yield Path(r) / n


def read_text(p: Path, limit: int = MAX_CHARS_PER_FILE) -> str | None:
    try:
        if p.stat().st_size > 3_000_000 or p.stat().st_size < 400:
            return None
        s = p.read_bytes().decode("utf-8", errors="ignore").replace("\r\n", "\n").replace(SEP, " ")
    except OSError:
        return None
    if re.search(r"(hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})", s):
        return None  # never ingest anything token-like
    if len(s) > limit:
        cut = random.Random(p.name).randint(0, len(s) - limit)
        s = s[cut:cut + limit]
    return s


def collect_docs(rng: random.Random) -> dict[str, list[tuple[str, str]]]:
    ext2cat = {e: c for c, es in CATS.items() for e in es}
    out: dict[str, list[tuple[str, str]]] = {c: [] for c in CATS}
    for p in iter_files(REPO):
        cat = ext2cat.get(p.suffix.lower())
        if p.name == "Dockerfile":
            cat = "shell"
        if not cat:
            continue
        t = read_text(p)
        if t:
            out[cat].append((str(p.relative_to(REPO)), t))
    # stdlib (PSF-licensed) sources + docstrings
    std = Path(sysconfig.get_paths()["stdlib"])
    stdl = []
    for p in sorted(std.glob("*.py")):
        t = read_text(p, 100_000)
        if t:
            stdl.append((f"stdlib/{p.name}", t))
    out["stdlib"] = stdl
    for c in out:
        rng.shuffle(out[c])
    return out


# ---------------------------------------------------------------- think prompts (official Qwen4 template)
def py_snippets(files: list[tuple[str, str]], rng: random.Random, limit: int):
    res = []
    for name, src in files:
        try:
            tree = ast.parse(src)
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno and node.end_lineno - node.lineno >= 4:
                seg = ast.get_source_segment(src, node)
                if seg and 200 < len(seg) < 2500:
                    args = [a.arg for a in node.args.args]
                    res.append((name, node.name, args, ast.get_docstring(node) or "", seg))
    rng.shuffle(res)
    return res[:limit]


def make_think_convs(tok, py_files, docs, rng: random.Random, token_budget: int):
    """Templated ES/EN reasoning conversations grounded in real local code/doc text."""
    snippets = py_snippets(py_files, rng, 4000)
    doc_paras = []
    for _, t in docs:
        for para in re.split(r"\n\s*\n", t):
            if 300 < len(para) < 1500 and not para.lstrip().startswith(("```", "|", "#")):
                doc_paras.append(para.strip())
    rng.shuffle(doc_paras)
    convs, total, i = [], 0, 0
    while total < token_budget and (i < len(snippets) or i < len(doc_paras)):
        es = rng.random() < 0.5
        if i % 2 == 0 and i // 2 < len(snippets):
            name, fn, args, doc, seg = snippets[i // 2]
            if es:
                u = f"Explica quÃ© hace la funciÃ³n `{fn}` de `{name}` y quÃ© casos borde debo vigilar.\n\n```python\n{seg}\n```"
                th = (f"Primero identifico la firma: `{fn}({', '.join(args)})`. Luego recorro el cuerpo lÃ­nea por lÃ­nea "
                      f"buscando ramas, bucles y efectos laterales. {('El docstring indica: ' + doc[:300]) if doc else 'No hay docstring, asÃ­ que infiero la intenciÃ³n del cÃ³digo.'} "
                      "DespuÃ©s reviso entradas vacÃ­as, tipos inesperados y errores de E/S. Verifico que la respuesta sea consistente con el cÃ³digo.")
                a = (f"`{fn}` recibe {len(args)} argumento(s): {', '.join(args) or 'ninguno'}. "
                     f"{doc[:400] if doc else 'Su lÃ³gica se resume en el cuerpo mostrado arriba.'}\n\nCasos borde: entradas vacÃ­as, valores `None` y fallos de lectura/escritura.")
            else:
                u = f"What does `{fn}` in `{name}` do, and which edge cases should I watch for?\n\n```python\n{seg}\n```"
                th = (f"Start with the signature `{fn}({', '.join(args)})`, then trace the body for branches, loops and side effects. "
                      f"{('The docstring says: ' + doc[:300]) if doc else 'There is no docstring, so I infer intent from the code.'} "
                      "Then I check empty inputs, unexpected types and I/O failures, and confirm the answer matches the code.")
                a = (f"`{fn}` takes {len(args)} argument(s): {', '.join(args) or 'none'}. "
                     f"{doc[:400] if doc else 'Its logic is summarised by the body shown above.'}\n\nEdge cases: empty inputs, `None` values and I/O failures.")
        else:
            para = doc_paras[i % len(doc_paras)] if doc_paras else ""
            if not para:
                i += 1
                continue
            if lang_of(para) == "es" or es:
                u = f"Resume este fragmento tÃ©cnico y extrae las decisiones clave:\n\n{para}"
                th = "Leo el fragmento, separo hechos de supuestos, listo cifras y restricciones, y compruebo que el resumen no aÃ±ada informaciÃ³n nueva."
                a = "Resumen: " + para[:500]
            else:
                u = f"Summarise this technical passage and extract the key decisions:\n\n{para}"
                th = "I read the passage, separate facts from assumptions, list figures and constraints, and check the summary adds nothing new."
                a = "Summary: " + para[:500]
        msgs = [{"role": "system", "content": "Eres un ingeniero de sistemas ML riguroso." if es else "You are a rigorous ML systems engineer."},
                {"role": "user", "content": u},
                {"role": "assistant", "reasoning_content": th, "content": a}]
        text = tok.apply_chat_template(msgs, tokenize=False).replace(SEP, " ")
        text = text.rsplit("<|im_start|>assistant\n<think>", 1)[0] if text.endswith("<|im_start|>assistant\n<think>") else text
        convs.append(text)
        total += len(text) // 3
        i += 1
    return convs


# ---------------------------------------------------------------- exact 512-token chunks
def exact_chunk(tok, ids: list[int], start: int):
    n = CHUNK_TOKENS
    for _ in range(8):
        window = ids[start:start + n]
        if len(window) < CHUNK_TOKENS - 8:
            return None
        text = tok.decode(window)
        if "\ufffd" in text or SEP in text:
            return None
        ids2 = encode(tok, text)
        if len(ids2) == CHUNK_TOKENS:
            return text, ids2
        n += CHUNK_TOKENS - len(ids2)
    return None


def pick_chunks(tok, sources: list[str], count: int, rng: random.Random, start_aligned: bool, used: set):
    got = []
    order = list(range(len(sources)))
    rng.shuffle(order)
    for idx in order:
        if len(got) >= count:
            break
        ids = encode(tok, sources[idx])
        if len(ids) < 700:
            continue
        for _ in range(6):
            s = 0 if start_aligned else rng.randint(0, len(ids) - 640)
            r = exact_chunk(tok, ids, s)
            if r and r[0] not in used:
                used.add(r[0])
                got.append(r)
                break
    return got


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--scale", type=float, default=1.0, help="scale token budgets of ple_freq_corpus")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    DATA.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    docs = collect_docs(rng)
    print({k: len(v) for k, v in docs.items()})

    # ---- ple_freq_corpus
    freq_docs: list[tuple[str, str, str]] = []  # (cat, lang, text)
    tok_by_cat: dict[str, int] = {}
    tok_by_lang: dict[str, int] = {}
    leftover = 0
    order = ["doc", "typst", "python", "native", "shell", "stdlib"]
    for cat in order:
        budget = int((BUDGET[cat] + leftover) * args.scale)
        leftover = 0
        used = 0
        for name, t in docs[cat]:
            if used >= budget:
                break
            n = len(encode(tok, t))
            used += n
            freq_docs.append((cat, lang_of(t), t))
            tok_by_lang[freq_docs[-1][1]] = tok_by_lang.get(freq_docs[-1][1], 0) + n
        tok_by_cat[cat] = used
        leftover = max(0, budget - used) if cat != "python" else 0
    convs = make_think_convs(tok, docs["python"] + docs["stdlib"], docs["doc"] + docs["typst"], rng,
                             int(BUDGET["think"] * args.scale))
    used = 0
    for t in convs:
        n = len(encode(tok, t))
        used += n
        freq_docs.append(("think", "es/en", t))
    tok_by_cat["think"] = used
    rng.shuffle(freq_docs)
    (DATA / "ple_freq_corpus.txt").write_text(SEP.join(t for _, _, t in freq_docs), encoding="utf-8", newline="")
    total_freq = sum(tok_by_cat.values())

    # ---- router_calib: 64 x 512 exact (mix of ES/EN docs, Typst, code, <think> chat template, stdlib)
    plan = [("doc", 12, False), ("typst", 8, False), ("python", 10, False), ("native", 4, False),
            ("shell", 2, False), ("stdlib", 6, False), ("think", 22, True)]
    crng = random.Random(args.seed + 1)
    used_txt: set = set()
    chunks: list[tuple[str, str]] = []
    for cat, cnt, aligned in plan:
        src = ["".join(convs[i:i + 3]) for i in range(0, len(convs), 3)] if cat == "think" else [t for _, t in docs[cat]]
        got = pick_chunks(tok, src, cnt, crng, aligned, used_txt)
        chunks += [(cat, g) for g in got]
    # top-up with python/doc if some category was short
    for cat in ("python", "doc", "typst"):
        while len(chunks) < N_CHUNKS:
            got = pick_chunks(tok, [t for _, t in docs[cat]], 1, crng, False, used_txt)
            if not got:
                break
            chunks += [(cat, got[0])]
    chunks = chunks[:N_CHUNKS]
    assert len(chunks) == N_CHUNKS, f"only {len(chunks)} chunks"
    crng.shuffle(chunks)
    texts = [c[1][0] for c in chunks]
    ids = [c[1][1] for c in chunks]
    (DATA / "router_calib.txt").write_text(SEP.join(texts), encoding="utf-8", newline="")
    import numpy as np
    arr = np.asarray(ids, dtype=np.int32)
    assert arr.shape == (N_CHUNKS, CHUNK_TOKENS)
    np.save(DATA / "router_calib_ids.npy", arr)

    # ---- verify by re-reading from disk
    back = (DATA / "router_calib.txt").read_text(encoding="utf-8").split(SEP)
    assert len(back) == N_CHUNKS and all(len(encode(tok, b)) == CHUNK_TOKENS for b in back)
    assert all(encode(tok, b) == ids[i] for i, b in enumerate(back))
    stats = {
        "router_calib": {"chunks": N_CHUNKS, "tokens_per_chunk": CHUNK_TOKENS, "total_tokens": N_CHUNKS * CHUNK_TOKENS,
                         "by_category": {c: sum(1 for k, _ in chunks if k == c) for c in {k for k, _ in chunks}}},
        "ple_freq_corpus": {"docs": len(freq_docs), "total_tokens": total_freq, "tokens_by_category": tok_by_cat,
                            "tokens_by_language_nonthink": tok_by_lang},
    }
    (DATA / "corpus_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

