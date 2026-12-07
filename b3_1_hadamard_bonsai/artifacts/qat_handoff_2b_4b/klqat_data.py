#!/usr/bin/env python3
"""KL-QAT data builder: 100 % free Hugging Face parquet streaming (no datasets-server, no API data costs).

  python klqat_data.py check-sources                          # metadata only: files exist + licences (no data downloaded)
  python klqat_data.py build --tokenizer-json tokenizer.json --out DATA [--seq 2048] [--train-tokens 28000000]

Outputs in DATA (all int32 token ids, rows of seq+1 tokens: inputs ids[:-1], targets ids[1:]):
  train_ids.npy/train_meta.json   packed per-domain rows (mix text/code/chat/reason), shuffled with a fixed seed
  heldout_ids.npy/heldout_meta    held-out rows from DIFFERENT parquet shards than train (per-domain labels)
  ood_ids.npy/ood_meta            clean OOD split from sources that never feed training (wikitext-2 test, gsm8k test)
  data_manifest.json              sources, licences (per HF card, to be verified), counts, de-dup statistics, sha256

Rules: parquet read directly through huggingface_hub.HfFileSystem row-group by row-group (the datasets-server returned HTTP 429);
chat/reasoning documents are rendered with the EXACT Qwen3.5 chat template (qwen35_chat_template.jinja, vendored from the model
repo, same jinja settings as transformers); the special tokens 248045/248046/248068/248069 are asserted on the tokenizer and in
the packed rows; training documents are dropped when they share any 32-token window with held-out/OOD (token level); chat-templated
documents additionally get a looser 8-gram check (template skeleton + frequent boilerplate removed; a shared run of >= 9 tokens, i.e. 2 consecutive hit windows, drops the doc) whose dropped fraction must stay <= 2 % of docs.
Never reads or prints credentials (all sources are public).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Iterator  # noqa: E402

import numpy as np  # noqa: E402

from klqat_paths import ensure_paths  # noqa: E402

HERE = ensure_paths()
import n3a1_config  # noqa: E402

EOT_ID, EOT_TEXT = 248044, "<|endoftext|>"
TEMPLATE_PATH = HERE / "qwen35_chat_template.jinja"
GRAM_BIG, GRAM_SMALL = 32, 8
MAX_FRAC_8GRAM = 0.02
MIN_RUN_8GRAM = 2                   # consecutive 8-gram hits needed to drop a chat doc (= shared run of >= 9 tokens)
PERMISSIVE = frozenset({"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0", "0bsd"})
SPECIAL_STRINGS = ("<|im_start|>", "<|im_end|>", EOT_TEXT)
THINK_STRINGS = ("<think>", "</think>")


# ------------------------------------------------------------------------------------------ sources
@dataclass(frozen=True)
class Source:
    name: str
    domain: str                    # text | code | chat | reason (train/heldout) or ood_*
    kind: str                      # text | code | chat | qa
    repo: str
    train_file: str | None
    held_file: str | None
    columns: tuple[str, ...]
    license: str                   # as stated on the HF dataset card at authoring time (orchestrator verifies)
    ood_file: str | None = None


SOURCES: tuple[Source, ...] = (
    Source("fineweb_edu", "text", "text", "HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet",
           "sample/10BT/001_00000.parquet", ("text",), "odc-by"),
    Source("github_code_clean", "code", "code", "codeparrot/github-code-clean", "data/train-00000-of-00880.parquet",
           "data/train-00001-of-00880.parquet", ("code", "license"), "apache-2.0 (dataset); files filtered to permissive licences"),
    Source("smoltalk", "chat", "chat", "HuggingFaceTB/smoltalk", "data/all/train-00000-of-00009.parquet",
           "data/all/train-00001-of-00009.parquet", ("messages",), "apache-2.0 (per smoltalk card; verify)"),
    Source("openmath_reasoning", "reason", "qa", "nvidia/OpenMathReasoning", "data/cot-00000-of-00144.parquet",
           "data/cot-00001-of-00144.parquet", ("problem", "generated_solution"), "cc-by-4.0"),
)
OOD_SOURCES: tuple[Source, ...] = (
    Source("wikitext2_test", "ood_wikitext", "text", "Salesforce/wikitext", None, None, ("text",), "cc-by-sa-3.0",
           ood_file="wikitext-2-raw-v1/test-00000-of-00001.parquet"),
    Source("gsm8k_test", "ood_gsm8k", "qa", "openai/gsm8k", None, None, ("question", "answer"), "mit",
           ood_file="main/test-00000-of-00001.parquet"),
)
DEFAULT_MIX = {"text": 0.25, "code": 0.25, "chat": 0.25, "reason": 0.25}


# ------------------------------------------------------------------------------------------ tokenizers
class HFTokenizer:
    """tokenizers.Tokenizer from a tokenizer.json (Qwen3.5). Special strings inside the text become the real special ids."""

    def __init__(self, path: Path):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(str(path))

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.t.encode_batch(texts, add_special_tokens=False)]

    def token_to_id(self, s: str) -> int | None:
        return self.t.token_to_id(s)

    def id_to_token(self, i: int) -> str | None:
        return self.t.id_to_token(i)


class FakeByteTokenizer:
    """TEST ONLY (offline verification): UTF-8 bytes -> ids 0..255, special strings -> the real Qwen3.5 special ids."""

    _SP = {EOT_TEXT: EOT_ID, **{v: k for k, v in n3a1_config.SPECIAL_TOKENS.items()}}
    _RX = re.compile("(" + "|".join(re.escape(s) for s in sorted(_SP, key=len, reverse=True)) + ")")

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        out = []
        for t in texts:
            ids: list[int] = []
            for part in self._RX.split(t):
                if part in self._SP:
                    ids.append(self._SP[part])
                elif part:
                    ids.extend(part.encode("utf-8"))
            out.append(ids)
        return out

    def token_to_id(self, s: str) -> int | None:
        return self._SP.get(s)

    def id_to_token(self, i: int) -> str | None:
        inv = {v: k for k, v in self._SP.items()}
        return inv.get(i)


def assert_special_tokens(tok) -> dict:
    """Hard assert: the 4 ChatML/think ids map to the expected strings, text -> single id, <|endoftext|> == 248044."""
    for tid, text in n3a1_config.SPECIAL_TOKENS.items():
        assert tok.token_to_id(text) == tid, f"{text!r}: expected id {tid}, got {tok.token_to_id(text)}"
        assert tok.id_to_token(tid) == text, f"id {tid}: expected {text!r}, got {tok.id_to_token(tid)!r}"
        assert tok.encode_batch([text])[0] == [tid], f"{text!r} does not tokenise to the single id {tid}"
    assert tok.token_to_id(EOT_TEXT) == EOT_ID, f"{EOT_TEXT} must be {EOT_ID}"
    return {"special_ids": sorted(n3a1_config.SPECIAL_TOKENS), "eot_id": EOT_ID}


# ------------------------------------------------------------------------------------------ exact chat template
def load_template(path: Path = TEMPLATE_PATH) -> str:
    return Path(path).read_text(encoding="utf-8")


def _jinja_env():
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg: str):
        raise jinja2.exceptions.TemplateError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)      # same settings as transformers
    env.filters["tojson"] = lambda x, indent=None: json.dumps(x, ensure_ascii=False, indent=indent)
    env.globals["raise_exception"] = raise_exception
    return env


class ChatRenderer:
    def __init__(self, template: str | None = None):
        self.template_text = template if template is not None else load_template()
        self.tpl = _jinja_env().from_string(self.template_text)

    def render(self, messages: list[dict], add_generation_prompt: bool = False) -> str:
        return self.tpl.render(messages=messages, add_generation_prompt=add_generation_prompt, tools=None,
                               enable_thinking=False)


def clean_messages(msgs) -> list[dict] | None:
    """Keep only well-formed [system?] user/assistant alternations that END with an assistant turn; else None."""
    out = []
    for m in msgs or []:
        role, content = m.get("role"), m.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str) or not content.strip():
            return None
        if any(s in content for s in SPECIAL_STRINGS):
            return None
        out.append({"role": role, "content": content})
    body = out[1:] if out and out[0]["role"] == "system" else out
    if not body or body[-1]["role"] != "assistant" or body[0]["role"] != "user":
        return None
    if any(m["role"] != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(body)):
        return None
    return out


# ------------------------------------------------------------------------------------------ streaming
def open_parquet(repo: str, path: str, local_root: Path | None):
    """pq.ParquetFile over a local mirror (offline tests) or lazily over the Hub (row-group range requests)."""
    import pyarrow.parquet as pq
    if local_root is not None:
        return pq.ParquetFile(str(Path(local_root) / repo.replace("/", "__") / path))
    from huggingface_hub import HfFileSystem
    return pq.ParquetFile(HfFileSystem().open(f"datasets/{repo}/{path}", "rb"))


def iter_rows(src: Source, path: str, local_root: Path | None, batch: int = 256) -> Iterator[dict]:
    pf = open_parquet(src.repo, path, local_root)
    for rb in pf.iter_batches(batch_size=batch, columns=list(src.columns)):
        cols = rb.to_pydict()
        for i in range(rb.num_rows):
            yield {c: cols[c][i] for c in src.columns}


def iter_docs(src: Source, path: str, local_root: Path | None, renderer: ChatRenderer) -> Iterator[str]:
    """Yield document TEXT (chat/qa already rendered through the exact template)."""
    for row in iter_rows(src, path, local_root):
        if src.kind in ("text", "code"):
            txt = row["text"] if src.kind == "text" else row["code"]
            if not isinstance(txt, str) or len(txt.strip()) < 200 and not src.domain.startswith("ood"):
                continue
            if src.kind == "code" and str(row.get("license", "")).lower() not in PERMISSIVE:
                continue
            if len(txt) > 40_000 or any(s in txt for s in SPECIAL_STRINGS + THINK_STRINGS):
                continue
            if src.domain == "ood_wikitext":
                txt = txt.strip()
                if not txt or txt.startswith("="):
                    continue
            yield txt
        elif src.kind == "chat":
            msgs = clean_messages(row["messages"])
            if msgs is not None:
                yield renderer.render(msgs)
        elif src.kind == "qa":
            q, a = ((row["problem"], row["generated_solution"]) if "problem" in row else (row["question"], row["answer"]))
            msgs = clean_messages([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
            if msgs is not None:
                yield renderer.render(msgs)


# ------------------------------------------------------------------------------------------ n-gram de-dup (token level)
_MULT = np.uint64(0x9E3779B97F4A7C15)


def ngram_hashes(ids: np.ndarray, n: int) -> np.ndarray:
    """64-bit polynomial rolling hash of every n-token window (uint64 wrap-around; collision odds ~2^-64 per pair)."""
    a = np.asarray(ids, dtype=np.uint64) + np.uint64(1)
    m = a.shape[0] - n + 1
    if m <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(m, dtype=np.uint64)
    for i in range(n):
        h = h * _MULT + a[i:i + m]
    return h


class GramIndex:
    def __init__(self, n: int):
        self.n, self._parts, self._sorted = n, [], np.zeros(0, dtype=np.uint64)

    def add(self, ids: np.ndarray) -> None:
        self._parts.append(ngram_hashes(ids, self.n))
        self._sorted = np.unique(np.concatenate(self._parts)) if self._parts else self._sorted

    def remove_hashes(self, drop: np.ndarray) -> None:
        self._sorted = np.setdiff1d(self._sorted, drop)
        self._parts = [self._sorted]

    def hit(self, ids: np.ndarray, min_run: int = 1) -> bool:
        """True if >= `min_run` CONSECUTIVE n-gram windows of ids are in the index (min_run=1: any window; min_run=2: a shared
        run of >= n+1 tokens). The loose chat 8-gram policy uses min_run=2 so that an isolated window straddling the chat-template
        boundary (one content token + template tokens) is not counted as overlap."""
        h = ngram_hashes(ids, self.n)
        if not (h.size and self._sorted.size):
            return False
        m = np.isin(h, self._sorted)
        if min_run <= 1:
            return bool(m.any())
        if m.size < min_run:
            return False
        run = np.convolve(m.astype(np.int32), np.ones(min_run, dtype=np.int32), mode="valid")
        return bool((run >= min_run).any())


def boilerplate_hashes(docs: list[np.ndarray], n: int, min_frac: float = 0.10) -> np.ndarray:
    """n-gram hashes present in >= min_frac of the given docs (chat-template skeleton such as
    '<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n')."""
    if not docs:
        return np.zeros(0, dtype=np.uint64)
    allh = np.concatenate([np.unique(ngram_hashes(d, n)) for d in docs])
    vals, cnt = np.unique(allh, return_counts=True)
    return vals[cnt >= max(2, int(np.ceil(min_frac * len(docs))))] if len(docs) > 1 else np.zeros(0, dtype=np.uint64)


def skeleton_hashes(renderer: "ChatRenderer", tok, n: int = GRAM_SMALL) -> np.ndarray:
    """n-gram hashes shared by EVERY rendering of several different dummy conversations = the pure chat-template skeleton.
    Removed from the 8-gram index so template boilerplate never counts as overlap, even when the held-out set has few docs."""
    sets = []
    for i, (u, a) in enumerate((("alpha one", "beta two"), ("gamma 3 three", "delta 44 four four"), ("epsilon", "zeta 5 5 5 five"))):
        txt = renderer.render([{"role": "user", "content": u}, {"role": "assistant", "content": a}])
        ids = np.asarray(tok.encode_batch([txt])[0], dtype=np.int64)
        sets.append(np.unique(ngram_hashes(ids, n)))
    out = sets[0]
    for s in sets[1:]:
        out = np.intersect1d(out, s)
    return out


# ------------------------------------------------------------------------------------------ packing
def pack_rows(doc_token_lists, row_len: int, n_rows: int, max_doc_tokens: int, sep: int = EOT_ID):
    """Concatenate docs (+sep) and cut fixed rows. Returns (rows int32 [<=n_rows,row_len], docs_used list[np.ndarray])."""
    rows, buf, used = [], [], []
    for toks in doc_token_lists:
        t = np.asarray(toks[:max_doc_tokens], dtype=np.int64)
        if t.size == 0:
            continue
        used.append(t)
        buf.append(np.concatenate([t, [sep]]))
        total = sum(b.size for b in buf)
        if total >= row_len:
            cat = np.concatenate(buf)
            while cat.size >= row_len and len(rows) < n_rows:
                rows.append(cat[:row_len].astype(np.int32))
                cat = cat[row_len:]
            buf = [cat] if cat.size else []
        if len(rows) >= n_rows:
            break
    return (np.stack(rows) if rows else np.zeros((0, row_len), dtype=np.int32)), used


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def batched(it: Iterator[str], tok, size: int = 64) -> Iterator[list[int]]:
    buf: list[str] = []
    for s in it:
        buf.append(s)
        if len(buf) >= size:
            yield from tok.encode_batch(buf)
            buf = []
    if buf:
        yield from tok.encode_batch(buf)


# ------------------------------------------------------------------------------------------ build
@dataclass
class Stats:
    seen: int = 0
    kept: int = 0
    dropped_32gram: int = 0
    dropped_8gram: int = 0
    rows: int = 0
    d: dict = field(default_factory=dict)


def build(a) -> int:
    tok = FakeByteTokenizer() if a.fake_tokenizer else HFTokenizer(a.tokenizer_json)
    special = assert_special_tokens(tok)
    renderer = ChatRenderer()
    local = Path(a.local_root) if a.local_root else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = a.seq + 1
    mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
    assert abs(sum(mix.values()) - 1.0) < 1e-6 and set(mix) == set(DEFAULT_MIX), f"bad --mix {mix}"
    stats: dict[str, Stats] = {}

    def doc_stream(src: Source, path: str):
        return batched(iter_docs(src, path, local, renderer), tok)

    # 1) held-out rows (different shard than train) --------------------------------------------------------------
    held_rows, held_dom, held_docs = [], [], {}
    for s in SOURCES:
        r, used = pack_rows(doc_stream(s, s.held_file), L, a.heldout_rows_per_domain, a.max_doc_tokens)
        assert r.shape[0] == a.heldout_rows_per_domain, f"held-out source {s.name} produced only {r.shape[0]} rows"
        held_rows.append(r)
        held_dom += [s.domain] * r.shape[0]
        held_docs[s.domain] = used
    held = np.concatenate(held_rows)
    big = GramIndex(GRAM_BIG)
    small = GramIndex(GRAM_SMALL)
    for row in held:
        big.add(row)
    chat_docs = [d for dom in ("chat", "reason") for d in held_docs[dom]]
    # 2) OOD rows (sources that never feed training), de-duplicated against held-out ----------------------------------
    ood_rows, ood_dom = [], []
    for s in OOD_SOURCES:
        st = stats.setdefault(s.domain, Stats())

        def clean(it):
            for ids in it:
                st.seen += 1
                if big.hit(np.asarray(ids)):
                    st.dropped_32gram += 1
                    continue
                st.kept += 1
                yield ids

        r, _ = pack_rows(clean(doc_stream(s, s.ood_file)), a.ood_len + 1, a.ood_rows_per_source, a.max_doc_tokens)
        assert r.shape[0] >= 1, f"OOD source {s.name} produced no rows"
        ood_rows.append(r)
        ood_dom += [s.domain] * r.shape[0]
    ood = np.concatenate(ood_rows)
    for row in ood:
        big.add(row)
    # 3) 8-gram index for chat-templated sources (boilerplate removed) -----------------------------------------------
    # ORCHESTRATOR FIX (2026-12-07): measured on the real corpus, the 8-gram rule against the held-out REASONING rows dropped 72 % of
    # OpenMathReasoning docs (formulaic CoT phrases are not contamination; the 32-gram rule dropped 0.07 %), so the first build failed with
    # 319/3416 reasoning rows. Reasoning docs now use the 8-gram rule only against the GSM8K OOD questions; chat docs keep the held-out chat rows.
    small_qa = GramIndex(GRAM_SMALL)
    for row in held[[i for i, d in enumerate(held_dom) if d == "chat"]]:
        small.add(row)
    for row in ood[[i for i, d in enumerate(ood_dom) if d == "ood_gsm8k"]]:
        small.add(row)
        small_qa.add(row)
    chat_only_docs = held_docs["chat"]
    skel = skeleton_hashes(renderer, tok, GRAM_SMALL)
    small.remove_hashes(np.union1d(boilerplate_hashes(chat_only_docs, GRAM_SMALL), skel))
    small_qa.remove_hashes(skel)
    # 4) training rows, per domain ---------------------------------------------------------------------------------------
    total_rows = int(a.train_tokens // L)
    tr_rows, tr_dom = [], []
    cache_dir = Path(a.cache_dir) if a.cache_dir else out / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = hashlib.sha256(json.dumps({"v": 2, "seq": a.seq, "train_tokens": a.train_tokens, "mix": mix, "max_doc": a.max_doc_tokens, "seed": a.seed,
                                    "held": a.heldout_rows_per_domain, "ood": a.ood_rows_per_source, "ood_len": a.ood_len, "tok": None if a.fake_tokenizer else sha256_file(Path(a.tokenizer_json))},
                                   sort_keys=True).encode()).hexdigest()[:16]
    for s in SOURCES:
        st = stats.setdefault(s.domain, Stats())
        want = int(round(total_rows * mix[s.domain]))
        chat_like = s.kind in ("chat", "qa")
        cpath = cache_dir / f"train_{s.domain}_{fp}.npz"
        if a.only_domain and s.domain != a.only_domain and not cpath.exists():
            continue
        if cpath.exists():
            z = np.load(cpath, allow_pickle=False)
            r = z["rows"]
            st.seen, st.kept, st.dropped_32gram, st.dropped_8gram, st.rows = (int(x) for x in z["stats"])
            print(f"[cache] {s.domain}: {r.shape[0]} rows loaded from {cpath.name}", file=sys.stderr, flush=True)
            tr_rows.append(r)
            tr_dom += [s.domain] * r.shape[0]
            continue

        def clean(it, st=st, chat_like=chat_like):
            for ids in it:
                st.seen += 1
                arr = np.asarray(ids[:a.max_doc_tokens])
                if big.hit(arr):
                    st.dropped_32gram += 1
                    continue
                if chat_like and (small_qa if s.kind == "qa" else small).hit(arr, MIN_RUN_8GRAM):
                    st.dropped_8gram += 1
                    continue
                st.kept += 1
                yield ids

        r, _ = pack_rows(clean(doc_stream(s, s.train_file)), L, want, a.max_doc_tokens)
        st.rows = int(r.shape[0])
        np.savez(cpath, rows=r.astype(np.int32), stats=np.array([st.seen, st.kept, st.dropped_32gram, st.dropped_8gram, st.rows], dtype=np.int64))
        print(f"[domain] {s.domain}: {r.shape[0]}/{want} rows (seen {st.seen}, kept {st.kept}, drop32 {st.dropped_32gram}, drop8 {st.dropped_8gram}) -> {cpath.name}", file=sys.stderr, flush=True)
        if r.shape[0] < want:
            print(f"WARNING: {s.name} yielded {r.shape[0]}/{want} rows (source exhausted)", file=sys.stderr)
        tr_rows.append(r)
        tr_dom += [s.domain] * r.shape[0]
    if a.only_domain:
        return 0                      # parallel mode: the domain rows are cached; assemble with a run WITHOUT --only-domain
    assert len(tr_rows) == len(SOURCES), f"missing cached domains: have {len(tr_rows)} of {len(SOURCES)}"
    short = {s.domain: (int(r.shape[0]), int(round(total_rows * mix[s.domain]))) for s, r in zip(SOURCES, tr_rows)
             if r.shape[0] < 0.5 * int(round(total_rows * mix[s.domain]))}
    if short:
        print(f"ERROR: sources yielded < 50 % of the requested rows (got, wanted): {short}", file=sys.stderr)
        return 5
    train = np.concatenate(tr_rows)
    perm = np.random.default_rng(a.seed).permutation(train.shape[0])
    train, tr_dom = train[perm], [tr_dom[i] for i in perm]
    # 5) post-conditions ------------------------------------------------------------------------------------------------
    for name, arr in (("train", train), ("heldout", held)):
        n3a1_config.assert_special_tokens_in_calib(arr)
    n3a1_config.assert_special_tokens_in_calib(ood[[i for i, d in enumerate(ood_dom) if d == "ood_gsm8k"]])
    frac8 = {d: (st.dropped_8gram / max(1, st.seen)) for d, st in stats.items() if d in ("chat", "reason")}
    policy_ok = all(v <= MAX_FRAC_8GRAM for v in frac8.values())
    for name, arr, dom in (("train", train, tr_dom), ("heldout", held, held_dom), ("ood", ood, ood_dom)):
        np.save(out / f"{name}_ids.npy", arr.astype(np.int32))
        (out / f"{name}_meta.json").write_text(json.dumps({"domains": dom, "row_len": int(arr.shape[1])}) + "\n",
                                               encoding="utf-8", newline="\n")
    man = {
        "schema": 1, "seq": a.seq, "row_len": L, "ood_row_len": a.ood_len + 1, "seed": a.seed, "mix": mix,
        "tokenizer": "fake-byte (TEST)" if a.fake_tokenizer else Path(a.tokenizer_json).name,
        "tokenizer_sha256": None if a.fake_tokenizer else sha256_file(Path(a.tokenizer_json)),
        "chat_template_sha256": hashlib.sha256(renderer.template_text.encode("utf-8")).hexdigest(),
        "special_tokens": special,
        "sources": [{"name": s.name, "domain": s.domain, "repo": s.repo, "train_file": s.train_file, "held_file": s.held_file,
                     "license": s.license} for s in SOURCES],
        "ood_sources": [{"name": s.name, "domain": s.domain, "repo": s.repo, "file": s.ood_file, "license": s.license}
                        for s in OOD_SOURCES],
        "counts": {"train_rows": int(train.shape[0]), "heldout_rows": int(held.shape[0]), "ood_rows": int(ood.shape[0]),
                   "train_tokens": int(train.size)},
        "dedup": {d: {"docs_seen": st.seen, "docs_kept": st.kept, "dropped_32gram": st.dropped_32gram,
                      "dropped_8gram": st.dropped_8gram, "rows": st.rows} for d, st in sorted(stats.items())},
        "dedup_policy": {"gram_big": GRAM_BIG, "gram_small_chat": GRAM_SMALL, "min_run_8gram": MIN_RUN_8GRAM, "max_frac_8gram": MAX_FRAC_8GRAM,
                         "frac_8gram": frac8, "policy_8gram_ok": policy_ok},
        "files_sha256": {f"{n}_ids.npy": sha256_file(out / f"{n}_ids.npy") for n in ("train", "heldout", "ood")},
        "license_note": "licences copied from HF dataset cards at authoring time; the orchestrator must verify before release",
    }
    (out / "data_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"counts": man["counts"], "policy_8gram_ok": policy_ok, "frac_8gram": frac8}, indent=1))
    return 0 if policy_ok else 4


def verify_split_disjoint(data: Path) -> dict:
    """Independent post-check (re-reads the .npy files): number of train rows sharing any 32-token window with held-out/OOD."""
    train = np.load(data / "train_ids.npy").astype(np.int64)
    ref = [np.load(data / f"{n}_ids.npy").astype(np.int64) for n in ("heldout", "ood")]
    idx = np.unique(np.concatenate([ngram_hashes(r, GRAM_BIG) for rows in ref for r in rows]))
    bad = sum(int(np.isin(ngram_hashes(r, GRAM_BIG), idx).any()) for r in train)
    return {"train_rows": int(train.shape[0]), "rows_with_32gram_overlap": bad}


def check_sources() -> int:
    """Metadata only (HfApi.list_repo_files + dataset card licence). Downloads no data."""
    from huggingface_hub import HfApi
    api, rc = HfApi(), 0
    for s in SOURCES + OOD_SOURCES:
        files = set(api.list_repo_files(s.repo, repo_type="dataset"))
        want = [f for f in (s.train_file, s.held_file, s.ood_file) if f]
        miss = [f for f in want if f not in files]
        lic = None
        try:
            ci = api.dataset_info(s.repo).card_data
            lic = ci.get("license") if ci else None
        except Exception:  # noqa: BLE001
            pass
        print(json.dumps({"source": s.name, "repo": s.repo, "missing_files": miss, "card_license": lic, "assumed": s.license}))
        rc |= 1 if miss else 0
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-sources")
    b = sub.add_parser("build")
    b.add_argument("--tokenizer-json", type=Path, default=None, help="Qwen3.5 tokenizer.json (12.8 MB, fetched by the orchestrator)")
    b.add_argument("--fake-tokenizer", action="store_true", help="TEST ONLY: byte tokenizer with the real special ids")
    b.add_argument("--local-root", type=Path, default=None, help="TEST ONLY: local parquet mirror <root>/<org>__<repo>/<path>")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--seq", type=int, default=2048)
    b.add_argument("--train-tokens", type=float, default=28e6)
    b.add_argument("--mix", default=",".join(f"{k}={v}" for k, v in DEFAULT_MIX.items()))
    b.add_argument("--heldout-rows-per-domain", type=int, default=16)
    b.add_argument("--ood-rows-per-source", type=int, default=32)
    b.add_argument("--ood-len", type=int, default=512, help="OOD context (llama-perplexity -c 512 style; score from 256)")
    b.add_argument("--max-doc-tokens", type=int, default=4096)
    b.add_argument("--seed", type=int, default=1234)
    b.add_argument("--only-domain", choices=sorted(DEFAULT_MIX), default=None, help="compute+cache ONE train domain and exit (run the 4 in parallel, then assemble without it)")
    b.add_argument("--cache-dir", type=Path, default=None, help="per-domain cache (default <out>/.cache)")
    v = sub.add_parser("verify-disjoint")
    v.add_argument("--data", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "check-sources":
        return check_sources()
    if a.cmd == "verify-disjoint":
        r = verify_split_disjoint(a.data)
        print(json.dumps(r))
        return 0 if r["rows_with_32gram_overlap"] == 0 else 4
    if not a.fake_tokenizer and a.tokenizer_json is None:
        ap.error("--tokenizer-json is required (or --fake-tokenizer for offline tests)")
    a.train_tokens = int(a.train_tokens)
    return build(a)


if __name__ == "__main__":
    raise SystemExit(main())
