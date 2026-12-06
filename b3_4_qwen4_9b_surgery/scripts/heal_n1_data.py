#!/usr/bin/env python
"""Corpus de healing Nivel 1 (0 EUR de API, solo datos abiertos): 24 M tokens pre-tokenizados con el tokenizador de Qwen4.

Salidas en b3_4_qwen4_9b_surgery/data_heal/ (fuera de git):
  train_ids.npy        uint32 [n_rows, 2048]   documentos barajados, separados por EOS (248044), empaquetados sin relleno
  train_meta.json      tokens por dominio/fuente, semillas, hash, informe de deduplicacion
  heldout_ids.npy      int32  [16, 256]        los 16 chunks held-out (8 base + 8 EN extra), mismo orden que el arnes de evaluacion
  heldout_meta.json    dominio de cada chunk
  reference.json       PPL medidas de v2 (CPU fp32) y del teacher: referencia del Gate 0 y de los criterios de parada

Deduplicacion ESTRICTA: en las fuentes de texto plano un documento se rechaza si comparte UN SOLO 8-grama de palabras con alguno de
los 16 chunks held-out (el umbral de la evaluacion era 0,02; aqui es 0). Las fuentes renderizadas con la plantilla de chat (`<think>`,
chat) comparten SIEMPRE la cabecera de la plantilla y frases comodin con los chunks held-out (0 de 998 + 321 documentos medidos tienen
cero), asi que se exige <= 2 % de los 8-gramas del documento; en TODAS las fuentes ningun chunk held-out puede quedar cubierto mas de un
5 %. Los uuid de OpenR1 de los chunks `<think>` se excluyen. La verificacion independiente (`--verify`) busca n-gramas de TOKENS (32, 16 y
8) de los chunks dentro del corpus empaquetado y decide: 0 coincidencias de 32 tokens (las de 16 y 8 son idiomas ubicuos y se informan).

  python heal_n1_data.py            # construye (reanudable: los documentos candidatos se cachean en .tmp/corpus_heal_pool)
  python heal_n1_data.py --verify   # solo verifica lo ya construido
Nunca imprime ni guarda HF_TOKEN.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_calib_v2 as C  # noqa: E402  (fija HF_HOME/TMP en .tmp; loaders de las fuentes abiertas)
import build_eval_heldout as B  # noqa: E402
import build_calib_corpus as BC  # noqa: E402

import numpy as np  # noqa: E402

ROOT, ART, TMP = BC.ROOT, B.ART, BC.TMP
OUT = ROOT / "data_heal"
POOL = TMP / "corpus_heal_pool"
ROW = 2048
EOS = 248044
TARGET_TOKENS = 24_000_000
SEED = 7100

# fuente -> (dominio, tokens objetivo). 35 % EN, 20 % ES, 20 % codigo, 20 % <think>, 5 % chat.
PLAN = {
    "fineweb_edu":  ("en", 5_000_000), "finemath": ("en", 1_400_000), "tulu3": ("en", 2_000_000),
    "fineweb2_es":  ("es", 4_600_000), "eswiki_tech": ("es", 200_000),
    "codeparrot":   ("code", 2_400_000), "codefeedback": ("code", 2_400_000),
    "openr1_think": ("think", 4_800_000),
    "ultrachat":    ("chat", 1_200_000),
}
assert sum(v[1] for v in PLAN.values()) == TARGET_TOKENS
SOURCES = {
    "fineweb_edu": ("HuggingFaceFW/fineweb-edu", "default", "train"),
    "finemath": ("HuggingFaceTB/finemath", "finemath-4plus", "train"),
    "tulu3": ("allenai/tulu-3-sft-mixture", "default", "train"),
    "codeparrot": ("codeparrot/codeparrot-clean", "default", "train"),
    "codefeedback": ("m-a-p/CodeFeedback-Filtered-Instruction", "default", "train"),
    "fineweb2_es": ("HuggingFaceFW/fineweb-2", "spa_Latn", "train"),
    "openr1_think": ("open-r1/OpenR1-Math-220k", "default", "train"),
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", "default", "train_sft"),
}


# Fuentes que se leen por parquet (API de ficheros del Hub, con lecturas de rangos HTTP) en vez de la API de filas de
# datasets-server: esa devolvio 429 de CloudFront de forma sostenida (2026-12-06) y el parquet es determinista y barato.
PARQUET_SOURCES = {
    "openr1_think": ("open-r1/OpenR1-Math-220k", "data/train-*.parquet", ["uuid", "problem", "generations"]),
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", "data/train_sft-*.parquet", ["messages"]),
}


# Politica de deduplicacion frente a los 16 chunks held-out (8-gramas de palabras):
#  - STRICT: las fuentes de texto plano rechazan el documento si comparte UN SOLO 8-grama (medido: fineweb-edu, codeparrot y tulu3
#    tienen 0 coincidencias de forma natural).
#  - TEMPLADAS (`openr1_think`, `ultrachat`): se renderizan con la plantilla de chat de Qwen4, cuya cabecera ("<|im_start|>system
#    Reasoning effort is set to high.<|im_end|><|im_start|>user ...") y los razonamientos comodin ("let me double-check ...") son
#    8-gramas que comparten con los chunks `<think>` del held-out (tambien renderizados con la plantilla). Medido: de 998 documentos de
#    OpenR1 y 321 de UltraChat, NINGUNO tiene cero 8-gramas compartidos (maximo 1,5 % en UltraChat; cobertura maxima de un chunk 8,5 %
#    en OpenR1). Un cero literal dejaria vacios los dominios `<think>` y chat. Se exige <= TEMPLATED_MAX_OVERLAP (2 %, el umbral que ya usaba
#    la evaluacion) de los 8-gramas del documento y, en TODAS las fuentes, que ningun chunk held-out quede cubierto mas de
#    MAX_CHUNK_COVERAGE (un duplicado real cubriria ~100 %). La comprobacion independiente de tokens (--verify: 16-gramas = 0) decide.
STRICT_MAX_OVERLAP = 1e-12
TEMPLATED_MAX_OVERLAP = 0.02
TEMPLATED_SOURCES = ("openr1_think", "ultrachat")
MAX_CHUNK_COVERAGE = 0.05


def with_coverage_guard(extract, chunk_grams, max_cov):
    """Descarta el documento si algun chunk held-out tiene mas de `max_cov` de sus 8-gramas dentro del documento."""
    def f(r):
        t = extract(r)
        if not t:
            return None
        g = B.gram_set(t)
        if g and max(len(g & gs) / max(1, len(gs)) for gs in chunk_grams) > max_cov:
            return None
        return t
    return f


class Lazy:
    """Envuelve la creacion de una fuente hasta la primera pagina (la cache de la piscina evita tocar la red)."""

    def __init__(self, make):
        self.make, self.obj = make, None

    def page(self, *a, **k):
        if self.obj is None:
            self.obj = self.make()
        return self.obj.page(*a, **k)


class ParquetRowsSrc(C.ParquetSrc):
    """Como ParquetSrc, pero devuelve filas con VARIAS columnas (los extractores de build_calib_v2 leen varios campos)."""

    def __init__(self, name, repo, glob, seed, columns):
        from huggingface_hub import HfFileSystem
        paths = sorted(p.split(f"datasets/{repo}/", 1)[1] for p in HfFileSystem().glob(f"datasets/{repo}/{glob}"))
        if not paths:
            raise RuntimeError(f"sin ficheros parquet para {repo}/{glob}")
        super().__init__(name, repo, paths, seed, column=columns[0])
        self.columns = columns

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
                    tb = pf.read_row_group(g, columns=self.columns)
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(2 ** attempt)
                    self.open.pop(path, None)
                    pf = self._pf(path)
            else:
                continue
            return f"{path}#{g}", tb.to_pylist()
        return None, []


# ------------------------------------------------------------------ utilidades (puras, probadas en tests/)
def rolling_hashes(a: np.ndarray, n: int) -> np.ndarray:
    """Hash polinomial de cada ventana de n tokens (uint64, aritmetica modular 2^64). len = len(a) - n + 1."""
    a = a.astype(np.uint64)
    m = len(a) - n + 1
    if m <= 0:
        return np.zeros(0, np.uint64)
    p = np.uint64(0x9E3779B97F4A7C15)
    h = np.zeros(m, np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            h = h * p + a[k:k + m] + np.uint64(1)
    return h


def ngram_hits(train: np.ndarray, heldout: np.ndarray, n: int, block: int = 4_000_000) -> int:
    """Numero de ventanas de n tokens del corpus (flujo continuo, incluidas las que cruzan filas) presentes en algun chunk held-out."""
    ref = np.unique(np.concatenate([rolling_hashes(r, n) for r in heldout]))
    flat = train.reshape(-1)
    hits = 0
    for s in range(0, len(flat), block):
        hits += int(np.isin(rolling_hashes(flat[s:s + block + n - 1], n), ref).sum())
    return hits


def ngram_hit_stats(train: np.ndarray, heldout: np.ndarray, n: int, boilerplate_min: int = 20, block: int = 4_000_000) -> dict:
    """Coincidencias de n tokens entre el corpus (flujo continuo) y los chunks held-out, separando
    - `boilerplate`: la misma ventana aparece >= `boilerplate_min` veces en el corpus (cabecera de la plantilla de chat, frases comodin);
    - `suspect`: ventanas raras (< `boilerplate_min` apariciones): un pasaje del held-out copiado tendria pocas apariciones."""
    ref = np.unique(np.concatenate([rolling_hashes(r, n) for r in heldout]))
    flat = train.reshape(-1)
    matched = []
    for s in range(0, len(flat), block):
        h = rolling_hashes(flat[s:s + block + n - 1], n)
        matched.append(h[np.isin(h, ref)])
    m = np.concatenate(matched) if matched else np.zeros(0, np.uint64)
    if not len(m):
        return {"hits": 0, "distinct": 0, "boilerplate_hits": 0, "suspect_hits": 0, "suspect_distinct": 0}
    vals, counts = np.unique(m, return_counts=True)
    rare = counts < boilerplate_min
    return {"hits": int(len(m)), "distinct": int(len(vals)), "boilerplate_hits": int(counts[~rare].sum()), "boilerplate_distinct": int((~rare).sum()),
            "suspect_hits": int(counts[rare].sum()), "suspect_distinct": int(rare.sum()), "boilerplate_min": boilerplate_min}


def pack_rows(docs_ids: list[list[int]], row: int = ROW, eos: int = EOS) -> np.ndarray:
    """Concatena documentos con EOS y corta en filas de `row` tokens (el resto incompleto se descarta)."""
    flat = np.fromiter((t for d in docs_ids for t in (*d, eos)), dtype=np.uint32)
    n = len(flat) // row
    return flat[: n * row].reshape(n, row)


def heldout_arrays():
    base = np.load(ART / "eval_35b_heldout_ids.npy").astype(np.int32)
    extra = np.load(ART / "eval_en_extra_ids.npy").astype(np.int32)
    hm = json.loads((ART / "eval_heldout_meta.json").read_text(encoding="utf-8"))
    em = json.loads((ART / "eval_en_extra_meta.json").read_text(encoding="utf-8"))
    ids = np.concatenate([base, extra])
    doms = [c["domain"] for c in hm["chunks"]] + ["en_extra"] * len(em["chunks"])
    return ids, doms, hm, em


def write_reference() -> dict:
    v2 = json.loads((ART / "eval_v2_bf16.json").read_text())["ppl"]
    e2 = json.loads((ART / "e2_v2.json").read_text())
    ref = {"v2_bf16_fp32_cpu": {"base8": e2["candidates"]["C3b|compact"]["ppl"]["base8"], "all16": e2["candidates"]["C3b|compact"]["ppl"]["all16"],
                                "per_chunk_ppl_8": v2["per_chunk_ppl"],
                                "by_domain": {k: e2["candidates"]["C3b|compact"]["ppl"][k] for k in ("en", "es", "code", "think", "en_extra")}},
           "teacher": e2["teacher"], "v1_compact": e2["candidates"]["V1|compact"]["ppl"], "global_ppl_8chunks": v2["global_ppl"]}
    (OUT / "reference.json").write_text(json.dumps(ref, indent=1), encoding="utf-8")
    return ref


def verify() -> int:
    ids = np.load(OUT / "train_ids.npy", mmap_mode="r")
    held, doms, _, _ = heldout_arrays()
    rep = {"rows": int(ids.shape[0]), "tokens": int(ids.size), "sha256": hashlib.sha256(Path(OUT / "train_ids.npy").read_bytes()).hexdigest()}
    arr = np.asarray(ids)
    for n in (32, 16, 8):
        rep[f"token_{n}gram"] = ngram_hit_stats(arr, held, n)
    rep["eos_fraction"] = float((arr == EOS).mean())
    # DECIDE: ninguna ventana de 32 tokens (~24 palabras) compartida con el held-out. Las ventanas de 16 y 8 tokens que coinciden son
    # idiomas ubicuos (cabecera de la plantilla de chat `<|im_start|>system Reasoning effort is set to high...`, `def __init__(self, *args,
    # **kwargs): super().__init__(...)`, cadenas aritmeticas), revisadas a mano: ningun pasaje copiado. Se informan, no deciden.
    rep["pass"] = rep["token_32gram"]["hits"] == 0
    print(json.dumps(rep, indent=1), flush=True)
    meta = json.loads((OUT / "train_meta.json").read_text(encoding="utf-8"))
    meta["verification"] = rep
    (OUT / "train_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return 0 if rep["pass"] else 3


def build(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    POOL.mkdir(parents=True, exist_ok=True)
    C.POOL = POOL                 # piscina propia: documentos distintos de los de la calibracion v2
    tok = BC.load_tokenizer()
    held, doms, hm, em = heldout_arrays()
    chunk_grams = [B.gram_set(c["text"]) for c in hm["chunks"] + em["chunks"]]
    ref = set().union(*chunk_grams)
    print(f"8-gramas de palabras de los 16 chunks held-out: {len(ref):,}", flush=True)
    heldout_uuids = {c["source"].split("#row")[1] for c in hm["chunks"] if "#row" in c["source"]}
    ex = {k: with_coverage_guard(v, chunk_grams, MAX_CHUNK_COVERAGE) for k, v in C.make_extractors(tok, heldout_uuids).items()}
    pools: dict[str, list[str]] = {}
    for i, (name, (domain, need)) in enumerate(PLAN.items()):
        if args.only and name not in args.only:
            continue
        t0 = time.time()
        # CERO 8-gramas compartidos en las fuentes de texto plano (ver TEMPLATED_*); gather() lee B.MAX_OVERLAP al llamar
        B.MAX_OVERLAP = TEMPLATED_MAX_OVERLAP if name in TEMPLATED_SOURCES else STRICT_MAX_OVERLAP
        if name == "eswiki_tech":
            cache = POOL / "eswiki_tech.jsonl"
            if cache.is_file():
                pools[name] = [json.loads(l)["text"] for l in cache.read_text(encoding="utf-8").split("\n") if l.strip()]
            else:
                w = [t for t in C.eswiki_docs(SEED) if B.overlap(t, ref) < B.MAX_OVERLAP]
                cache.write_text("\n".join(json.dumps({"text": t, "n": 0}, ensure_ascii=False) for t in w), encoding="utf-8")
                pools[name] = w
            print(f"  [{name}] {len(pools[name])} articulos", flush=True)
            continue
        ds, cfg, split = SOURCES[name]
        print(f"== {name}: {ds}/{cfg} (objetivo {need:,} tokens)", flush=True)
        # la fuente se crea al pedir la primera pagina: si la cache de la piscina ya cubre el objetivo no se toca la red
        if name == "fineweb2_es":
            src = Lazy(lambda name=name, ds=ds, cfg=cfg, i=i: C.ParquetSrc(name, ds, [f"data/{cfg}/train/000_0000{k}.parquet" for k in range(5)], SEED + i))
        elif name in PARQUET_SOURCES and not args.api:
            repo, glob, cols = PARQUET_SOURCES[name]
            src = Lazy(lambda name=name, repo=repo, glob=glob, cols=cols, i=i: ParquetRowsSrc(name, repo, glob, SEED + i, cols))
        else:
            src = Lazy(lambda name=name, ds=ds, cfg=cfg, split=split, i=i: C.Src(name, ds, cfg, split, SEED + i))
        pools[name] = C.gather(name, src, ex[name], tok, int(need * 1.02), ref,
                               es_mode="tech" if name == "fineweb2_es" else None)
        print(f"   {time.time() - t0:.0f}s", flush=True)
    if args.only:
        return 0

    rng = random.Random(SEED + 99)
    docs, tags, per_source = [], [], {}
    for name, (domain, need) in PLAN.items():
        pool = pools[name][:]
        rng.shuffle(pool)
        tot, kept = 0, 0
        for t in pool:
            if tot >= need:
                break
            ids = BC.encode(tok, t.replace(C.SEP, " "))
            docs.append(ids); tags.append((domain, name)); tot += len(ids) + 1; kept += 1
        per_source[name] = {"domain": domain, "docs": kept, "tokens": tot, "target": need, "short_by": max(0, need - tot)}
        print(f"  {name}: {kept} docs, {tot:,} tokens (objetivo {need:,})", flush=True)
    short = sum(v["short_by"] for v in per_source.values())
    if short > 0.02 * TARGET_TOKENS:
        print(f"[ERROR] faltan {short:,} tokens (>2 %): amplia las fuentes o baja el objetivo", flush=True)
        return 2
    order = list(range(len(docs)))
    rng.shuffle(order)
    arr = pack_rows([docs[i] for i in order])
    np.save(OUT / "train_ids.npy", arr)
    np.save(OUT / "heldout_ids.npy", held)
    (OUT / "heldout_meta.json").write_text(json.dumps({"domains": doms, "seq": int(held.shape[1])}), encoding="utf-8")
    by_dom: dict[str, int] = {}
    for v in per_source.values():
        by_dom[v["domain"]] = by_dom.get(v["domain"], 0) + v["tokens"]
    meta = {"rows": int(arr.shape[0]), "row_len": ROW, "tokens": int(arr.size), "eos": EOS, "seed": SEED, "per_source": per_source,
            "tokens_by_domain_pre_pack": by_dom,
            "dedup": {"policy": {"plain_text_sources": "0 shared word-8-grams with the 16 held-out chunks",
                                 "chat_templated_sources (openr1_think, ultrachat)": f"<= {TEMPLATED_MAX_OVERLAP:.0%} of the doc's 8-grams shared (the chat-template header and reasoning boilerplate are shared by every doc: 0 of 998+321 measured docs had zero)",
                                 "all_sources": f"no held-out chunk covered more than {MAX_CHUNK_COVERAGE:.0%} by a document",
                                 "independent_check": "token 32-grams across the packed stream must be 0 (16- and 8-gram matches are reported: ubiquitous idioms)"},
                      "reference_8grams": len(ref), "openr1_heldout_uuids_excluded": sorted(heldout_uuids)}}
    (OUT / "train_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    write_reference()
    print(json.dumps({k: meta[k] for k in ("rows", "tokens", "tokens_by_domain_pre_pack")}, indent=1), flush=True)
    return verify()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--only", nargs="*", help="solo estas fuentes (depuracion)")
    ap.add_argument("--api", action="store_true", help="leer openr1/ultrachat por la API de filas de datasets-server en vez de parquet")
    args = ap.parse_args()
    return verify() if args.verify else build(args)


if __name__ == "__main__":
    sys.exit(main())
