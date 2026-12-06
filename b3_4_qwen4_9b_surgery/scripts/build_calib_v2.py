#!/usr/bin/env python
"""Calibration corpus v2 for the Qwen4 surgery: 100% open data, natural text, real chat template, de-duplicated.

Outputs (b3_4_qwen4_9b_surgery/data_v2/):
  router_calib_v2.txt / _ids.npy / _meta.json   192 chunks x EXACTLY 512 tokens (98,304), tagged by domain/source
  ple_freq_v2.txt / _meta.json                  ~4M tokens of whole documents, tagged by domain
  corpus_v2_stats.json

Data comes through the datasets-server rows API (HTTP streaming): nothing is cached by the `datasets` library and no
dataset is downloaded to disk. Pool pages are cached as small JSONL under .tmp/corpus_v2_pool/ (D:) so reruns are free.
Dedup: word 8-gram overlap (< 2%) against the held-out (8 base + 8 EN extra chunks) and the v1 corpora.
Never prints/stores HF_TOKEN.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_calib_corpus as BC  # noqa: E402  (fija HF_HOME/TMP en .tmp)
import build_eval_heldout as B  # noqa: E402

import numpy as np  # noqa: E402
import requests  # noqa: E402

ROOT, DATA, TMP, ART = BC.ROOT, BC.DATA, BC.TMP, B.ART
OUTD = ROOT / "data_v2"
POOL = TMP / "corpus_v2_pool"
os.environ["HF_DATASETS_CACHE"] = str(TMP / "hf_cache" / "datasets")
SEP = BC.SEP
API = "https://datasets-server.huggingface.co"
CHUNK = 512
PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense", "cc0-1.0"}
ES_TECH = ("datos", "algoritmo", "sistema", "modelo", "software", "programaci", "ciencia", "tecnolog", "energ", "física",
           "matemátic", "ingenier", "red ", "computaci", "informátic", "procesador", "memoria", "análisis", "método")

# (domain, source, kind) -> router chunks / ple tokens. Sums: router 192 chunks, ple 4.0M tokens.
PLAN = {
    "fineweb_edu":   dict(domain="en",    router=46, ple=1_000_000),
    "finemath":      dict(domain="en",    router=15, ple=250_000),
    "gsm8k":         dict(domain="en",    router=4,  ple=0),
    "tulu3":         dict(domain="en",    router=16, ple=350_000),
    "codeparrot":    dict(domain="code",  router=23, ple=400_000),
    "codefeedback":  dict(domain="code",  router=25, ple=400_000),
    "fineweb2_es":   dict(domain="es",    router=27, ple=1_000_000),
    "eswiki_tech":   dict(domain="es",    router=11, ple=0),
    "openr1_think":  dict(domain="think", router=15, ple=350_000),
    "ultrachat":     dict(domain="chat",  router=10, ple=250_000),
}
assert sum(v["router"] for v in PLAN.values()) == 192 and sum(v["ple"] for v in PLAN.values()) == 4_000_000


def hdr() -> dict:
    t = os.environ.get("HF_TOKEN", "").strip()
    return {"Authorization": f"Bearer {t}"} if t else {}


def get(path: str, params: dict, tries: int = 7):
    for a in range(tries):
        r = requests.get(f"{API}{path}", params=params, headers=hdr(), timeout=90)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            wait = float(r.headers.get("Retry-After", 0) or 0) or min(60, 2 ** a + random.random())
            time.sleep(wait)
            continue
        r.raise_for_status()
    raise RuntimeError(f"datasets-server {path} failed: {params.get('dataset')}")


class Src:
    """One source: yields row dicts from random pages (offsets drawn from a seeded RNG)."""

    def __init__(self, name, ds, cfg, split, seed, cap=300_000, exclude_offsets=()):
        self.name, self.ds, self.cfg, self.split = name, ds, cfg, split
        self.rng = random.Random(seed)
        self.cap, self.exclude = cap, exclude_offsets
        j = get("/rows", dict(dataset=ds, config=cfg, split=split, offset=0, length=1))
        self.total = min(int(j["num_rows_total"]), cap)
        self.seen = set()

    def page(self, length=100):
        for _ in range(50):
            off = self.rng.randrange(0, max(1, self.total - length))
            off -= off % length
            if off in self.seen or any(a <= off < b for a, b in self.exclude):
                continue
            self.seen.add(off)
            try:
                j = get("/rows", dict(dataset=self.ds, config=self.cfg, split=self.split, offset=off, length=length))
            except (RuntimeError, requests.RequestException):
                continue  # a single bad/overloaded page must not abort the whole build: try another offset
            return off, [r["row"] for r in j["rows"]]
        return None, []


class ParquetSrc:
    """Streams random row groups of remote parquet files with HTTP range reads (no download, no disk cache).
    Used where the rows API cannot read multi-GB parquet files (fineweb-2)."""

    def __init__(self, name, repo, paths, seed, column="text"):
        from huggingface_hub import HfFileSystem
        self.name, self.repo, self.paths, self.column = name, repo, paths, column
        self.rng = random.Random(seed)
        self.fs = HfFileSystem()
        self.open: dict = {}
        self.seen: set = set()

    def _pf(self, path):
        import pyarrow.parquet as pq
        if path not in self.open:
            fh = self.fs.open(f"datasets/{self.repo}/{path}", "rb")
            self.open[path] = (fh, pq.ParquetFile(fh))
        return self.open[path][1]

    def page(self, length=None):
        for _ in range(200):
            path = self.rng.choice(self.paths)
            pf = self._pf(path)
            g = self.rng.randrange(pf.metadata.num_row_groups)
            if (path, g) in self.seen:
                continue
            self.seen.add((path, g))
            for attempt in range(5):
                try:
                    tb = pf.read_row_group(g, columns=[self.column])
                    break
                except Exception:
                    time.sleep(2 ** attempt)
                    self.open.pop(path, None)
                    pf = self._pf(path)
            else:
                continue
            return f"{path}#{g}", [{self.column: t} for t in tb.column(self.column).to_pylist()]
        return None, []


def render_chat(tok, messages, gen_prompt=False):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen_prompt)


def make_extractors(tok, heldout_uuids):
    # minimos de longitud elegidos para que cada doc de router rinda >= 520 tokens (ventana exacta de 512)
    def fineweb(r):
        t = r.get("text", "")
        return t if 2600 <= len(t) <= 14000 and r.get("int_score", 3) >= 3 else None

    def plain(r):
        t = r.get("text", "")
        return t if 2600 <= len(t) <= 14000 else None

    buf: list[str] = []

    def gsm(r):  # problemas de ~150 tokens: se agrupan de 8 en 8 en un documento
        buf.append(f"Question: {r['question']}\nAnswer: {r['answer']}")
        if len(buf) < 8:
            return None
        t = "\n\n".join(buf)
        buf.clear()
        return t

    def tulu(r):
        m = r.get("messages") or []
        if len(m) < 2 or m[0]["role"] != "user" or m[1]["role"] != "assistant":
            return None
        t = f"{m[0]['content']}\n\n{m[1]['content']}"
        return t if 2600 <= len(t) <= 14000 else None

    def pycode(r):
        t = r.get("content", "")
        if r.get("license") not in PERMISSIVE or r.get("autogenerated") or not (2400 <= len(t) <= 20000):
            return None
        return t

    def cfb(r):
        t = f"{r['query']}\n\n{r['answer']}"
        return t if 2500 <= len(t) <= 14000 else None

    def es(r):
        t = r.get("text", "")
        if not (2800 <= len(t) <= 14000):
            return None
        return t

    def openr1(r):
        gens = r.get("generations") or []
        if not gens or not gens[0].lstrip().startswith("<think>") or str(r.get("uuid")) in heldout_uuids:
            return None
        prompt = render_chat(tok, [{"role": "user", "content": r["problem"]}], gen_prompt=True)
        tr = gens[0].lstrip()
        if prompt.rstrip().endswith("<think>"):
            tr = tr[len("<think>"):]
        return prompt + tr

    def ultra(r):
        m = r.get("messages") or []
        if len(m) < 2:
            return None
        t = render_chat(tok, m[:4])
        return t if len(t) >= 2400 else None

    return dict(fineweb_edu=fineweb, finemath=plain, gsm8k=gsm, tulu3=tulu, codeparrot=pycode, codefeedback=cfb,
                fineweb2_es=es, openr1_think=openr1, ultrachat=ultra)


def es_tech_score(t: str) -> int:
    low = t[:4000].lower()
    return sum(low.count(k) for k in ES_TECH)


def eswiki_docs(seed: int) -> list[str]:
    queries = ["algoritmo de ordenamiento", "base de datos relacional", "red neuronal artificial", "protocolo de comunicación",
               "sistema de control de versiones", "criptografía", "arquitectura de computadoras", "lenguaje ensamblador",
               "sistema distribuido", "procesamiento de señales", "compilador", "sistema operativo", "aprendizaje automático"]
    docs, seen = [], set()
    for q in queries:
        j = None
        for _ in range(8):
            r = requests.get(f"{API}/search", headers=hdr(), timeout=90,
                             params=dict(dataset="wikimedia/wikipedia", config="20231101.es", split="train", query=q, offset=0, length=12))
            if r.status_code == 503:
                time.sleep(15)
                continue
            if r.status_code == 200:
                j = r.json()
            break
        for row in (j or {}).get("rows", []):
            ro = row["row"]
            if ro["title"] not in seen and len(ro["text"]) >= 3500:
                seen.add(ro["title"])
                docs.append(ro["text"])
    return docs


def gather(name, src, extract, tok, need_tokens, ref, es_mode=None):
    """Collect de-duplicated documents until `need_tokens` tokens. Cached in the pool as JSONL."""
    cache = POOL / f"{name}.jsonl"
    docs, have = [], 0
    if cache.is_file():
        for ln in cache.read_text(encoding="utf-8").split("\n"):   # NO splitlines(): parte en U+2028/U+0085/\x1e que json.dumps(ensure_ascii=False) deja crudos
            if not ln.strip():
                continue
            d = json.loads(ln)
            docs.append(d["text"]); have += d["n"]
        if have >= need_tokens:
            print(f"  [{name}] cache: {len(docs)} docs, {have:,} tokens", flush=True)
            return docs
    f = cache.open("a", encoding="utf-8")
    tries = 0
    while have < need_tokens and tries < 400:
        tries += 1
        off, rows = src.page()
        if off is None:
            break
        for r in rows:
            t = extract(r)
            if not t:
                continue
            if es_mode == "tech" and es_tech_score(t) < 4:
                continue
            if B.overlap(t, ref) >= B.MAX_OVERLAP:
                continue
            n = len(BC.encode(tok, t))
            docs.append(t); have += n
            f.write(json.dumps({"text": t, "n": n}, ensure_ascii=False) + "\n")
            if have >= need_tokens:
                break
        f.flush()
    f.close()
    print(f"  [{name}] {len(docs)} docs, {have:,} tokens (pedidos {need_tokens:,})", flush=True)
    return docs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--only", nargs="*", help="solo estas fuentes (depuracion)")
    args = ap.parse_args()
    OUTD.mkdir(parents=True, exist_ok=True)
    POOL.mkdir(parents=True, exist_ok=True)
    tok = BC.load_tokenizer()
    # tokens especiales reales de Qwen4
    spec = {t: tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")}
    print("ids especiales:", spec, flush=True)
    assert spec["<|im_start|>"] == 248045 and spec["<|im_end|>"] == 248046, spec

    ref = set()
    for f in (DATA / "router_calib.txt", DATA / "ple_freq_corpus.txt"):
        ref |= B.gram_set(f.read_text(encoding="utf-8"))
    hm = json.loads((ART / "eval_heldout_meta.json").read_text(encoding="utf-8"))
    em = json.loads((ART / "eval_en_extra_meta.json").read_text(encoding="utf-8"))
    for c in hm["chunks"] + em["chunks"]:
        ref |= B.gram_set(c["text"])
    print(f"8-gramas de referencia (v1 + held-out): {len(ref):,}", flush=True)
    heldout_uuids = {c["source"].split("#row")[1] for c in hm["chunks"] if "#row" in c["source"]}

    S = {
        "fineweb_edu": ("HuggingFaceFW/fineweb-edu", "default", "train"),
        "finemath": ("HuggingFaceTB/finemath", "finemath-4plus", "train"),
        "gsm8k": ("openai/gsm8k", "main", "train"),
        "tulu3": ("allenai/tulu-3-sft-mixture", "default", "train"),
        "codeparrot": ("codeparrot/codeparrot-clean", "default", "train"),
        "codefeedback": ("m-a-p/CodeFeedback-Filtered-Instruction", "default", "train"),
        "fineweb2_es": ("HuggingFaceFW/fineweb-2", "spa_Latn", "train"),
        "openr1_think": ("open-r1/OpenR1-Math-220k", "default", "train"),
        "ultrachat": ("HuggingFaceH4/ultrachat_200k", "default", "train_sft"),
    }
    ex = make_extractors(tok, heldout_uuids)
    pools: dict[str, list[str]] = {}
    for i, (name, (ds, cfg, split)) in enumerate(S.items()):
        if args.only and name not in args.only:
            continue
        plan = PLAN[name]
        # tokens necesarios: router (chunks x ~700 tokens de margen por doc corto) + PLE
        need = plan["router"] * 1100 + plan["ple"]
        excl = [(5000, 5100), (40000, 40100)] if name == "openr1_think" else []
        print(f"== {name}: {ds}/{cfg}", flush=True)
        if name == "fineweb2_es":
            src = ParquetSrc(name, ds, [f"data/{cfg}/train/000_0000{k}.parquet" for k in range(5)], args.seed + i)
        else:
            src = Src(name, ds, cfg, split, args.seed + i, exclude_offsets=excl)
        mode = "tech" if name == "fineweb2_es" else None
        pools[name] = gather(name, src, ex[name], tok, need, ref, es_mode=mode)
    if not args.only or "eswiki_tech" in args.only:
        print("== eswiki_tech: wikimedia/wikipedia[es] (search)", flush=True)
        cache = POOL / "eswiki_tech.jsonl"
        if cache.is_file():
            pools["eswiki_tech"] = [json.loads(l)["text"] for l in cache.read_text(encoding="utf-8").split("\n") if l.strip()]
        else:
            w = [t for t in eswiki_docs(args.seed) if B.overlap(t, ref) < B.MAX_OVERLAP]
            cache.write_text("\n".join(json.dumps({"text": t, "n": 0}, ensure_ascii=False) for t in w), encoding="utf-8")
            pools["eswiki_tech"] = w
        print(f"  [eswiki_tech] {len(pools['eswiki_tech'])} articulos", flush=True)
    if args.only:
        return 0

    # ---------------- router: 192 chunks x 512 exactos, 3 intentos de ventana por doc
    rng = random.Random(args.seed + 99)
    chunks, used = [], set()
    for name, plan in PLAN.items():
        docs = pools[name][:]
        rng.shuffle(docs)
        got = 0
        aligned = name in ("openr1_think", "ultrachat")
        for t in docs:
            if got >= plan["router"]:
                break
            ids = BC.encode(tok, t)
            if len(ids) < CHUNK + 8:
                continue
            for _ in range(4):
                s = 0 if (aligned and got % 2 == 0) else rng.randint(0, len(ids) - CHUNK - 8)
                r = B.exact_chunk(tok, ids, s, CHUNK)
                if r and r[0] not in used and B.overlap(r[0], ref) < B.MAX_OVERLAP:
                    used.add(r[0])
                    chunks.append(dict(domain=plan["domain"], source=name, text=r[0], ids=r[1]))
                    got += 1
                    break
        print(f"router {name}: {got}/{plan['router']} chunks", flush=True)
        if got < plan["router"]:
            print("[ERROR] fuente insuficiente; sube `need` o cambia la semilla", flush=True)
            return 2
    rng.shuffle(chunks)
    arr = np.asarray([c["ids"] for c in chunks], dtype=np.int32)
    assert arr.shape == (192, CHUNK)
    (OUTD / "router_calib_v2.txt").write_text(SEP.join(c["text"] for c in chunks), encoding="utf-8", newline="")
    np.save(OUTD / "router_calib_v2_ids.npy", arr)
    (OUTD / "router_calib_v2_meta.json").write_text(json.dumps(
        [{"i": i, "domain": c["domain"], "source": c["source"]} for i, c in enumerate(chunks)], indent=0), encoding="utf-8")
    back = (OUTD / "router_calib_v2.txt").read_text(encoding="utf-8").split(SEP)
    assert len(back) == 192 and all(BC.encode(tok, b) == arr[i].tolist() for i, b in enumerate(back)), "round-trip de ids"

    # ---------------- PLE: documentos enteros hasta el objetivo por fuente (las usadas en router tambien valen)
    ple_docs, ple_meta, stats = [], [], {}
    for name, plan in PLAN.items():
        if not plan["ple"]:
            continue
        docs = pools[name][:]
        rng.shuffle(docs)
        tot = 0
        for t in docs:
            n = len(BC.encode(tok, t))
            if tot >= plan["ple"]:
                break
            ple_docs.append(t); ple_meta.append({"domain": plan["domain"], "source": name, "tokens": n}); tot += n
        stats[name] = tot
        print(f"ple {name}: {tot:,} tokens", flush=True)
    order = list(range(len(ple_docs)))
    rng.shuffle(order)
    (OUTD / "ple_freq_v2.txt").write_text(SEP.join(ple_docs[i].replace(SEP, " ") for i in order), encoding="utf-8", newline="")
    (OUTD / "ple_freq_v2_meta.json").write_text(json.dumps([ple_meta[i] for i in order]), encoding="utf-8")

    # ---------------- tokens especiales reales en think/chat
    sp_ids = set(spec.values())
    spc = {}
    for dom in ("think", "chat"):
        sel = arr[[i for i, c in enumerate(chunks) if c["domain"] == dom]]
        spc[dom] = {k: int((sel == v).sum()) for k, v in spec.items()}
        assert spc[dom]["<|im_start|>"] > 0, f"{dom}: sin <|im_start|> real"
    by_dom_r = {d: sum(1 for c in chunks if c["domain"] == d) * CHUNK for d in ("en", "code", "es", "think", "chat")}
    by_dom_p = {}
    for m in ple_meta:
        by_dom_p[m["domain"]] = by_dom_p.get(m["domain"], 0) + m["tokens"]
    st = {"router": {"chunks": 192, "tokens": 192 * CHUNK, "tokens_by_domain": by_dom_r, "special_token_counts": spc},
          "ple": {"docs": len(ple_docs), "tokens": sum(m["tokens"] for m in ple_meta), "tokens_by_domain": by_dom_p, "by_source": stats},
          "dedup": {"max_8gram_overlap": B.MAX_OVERLAP, "reference_8grams": len(ref)}, "special_ids": spec}
    (OUTD / "corpus_v2_stats.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    print(json.dumps(st, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
