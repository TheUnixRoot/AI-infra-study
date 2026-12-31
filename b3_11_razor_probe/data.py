#!/usr/bin/env python
"""Prepare every input of the RAZOR probe (CPU, 0 EUR, nothing of the 35B kept on disk).

Outputs in --work:
  calib_ids.npy            [128, 512] calibration tokens (never overlapping the held-out)
  heldout_ids.npy          [16, 256]  the committed held-out of b3_4 (8 base + 8 EN extra)
  probe_ids.npy/meta       factual cloze probes, right-padded
  ple_vectors.npz          teacher n-gram rows needed by any variant (streamed once from the 41 GB table)
  ple_rows_*.npy           row ids per group and per PLE variant (exact / 74k table rebuilt / 600k table)
  compact_{v2,v3}.pt       the two published compact tables
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import requests  # noqa: F401  (HttpFile probe)
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import io35  # noqa: E402
import make_probes  # noqa: E402
import tok as tokmod  # noqa: E402

SRC35 = "Qwen/Qwen4-35B-A3B"
MINE = "Theunixroot/Qwen4-9B-A3B"
HF = "https://huggingface.co"
CHUNK, N_CALIB = 512, 128
ART = REPO / "b3_4_qwen4_9b_surgery" / "artifacts"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ tokenizer
def load_tokenizer(work: Path):
    for name in ("tiktoken.model", "tokenizer_config.json"):
        if not (work / name).is_file():
            (work / name).write_bytes(io35.get_file(f"{HF}/{SRC35}/resolve/main/{name}"))
    enc = tokmod.load(work / "tiktoken.model")
    added = json.loads((work / "tokenizer_config.json").read_text())["added_tokens_decoder"]
    specials = dict(enc._special_tokens)
    for i, v in added.items():
        specials = {k: j for k, j in specials.items() if j != int(i)}
        specials[v["content"]] = int(i)
    import tiktoken
    return tiktoken.Encoding("qwen4full", pat_str=tokmod.PAT, mergeable_ranks=enc._mergeable_ranks,
                             special_tokens=specials)


# ------------------------------------------------------------------ remote parquet / text sources
class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range, enough for pyarrow."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        r = requests.get(io35.resolve(url), headers={"Range": "bytes=0-0"}, timeout=120)
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        data = io35.get_range(self.url, self.pos, end)
        self.pos = end
        return data


def parquet_rows(dataset: str, path: str, columns: list[str], groups: int, seed: int):
    """Rows of `groups` random row groups of one remote parquet file."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(HttpFile(f"{HF}/datasets/{dataset}/resolve/main/{path}"), pre_buffer=True)
    rng = random.Random(seed)
    order = list(range(pf.metadata.num_row_groups))
    rng.shuffle(order)
    for g in order[:groups]:
        rows = pf.read_row_group(g, columns=columns, use_threads=False).to_pylist()
        rng.shuffle(rows)
        yield from rows


def code_rows(seed: int, mib: int = 6):
    url = f"{HF}/datasets/codeparrot/codeparrot-clean/resolve/main/file-000000000001.json.gz"
    raw = io35.get_range(url, 0, mib * 2**20)
    text = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw).decode("utf-8", "ignore")
    rows = [json.loads(x) for x in text.split("\n")[:-1] if x]
    random.Random(seed).shuffle(rows)
    yield from rows


def chat_text(msgs: list[dict]) -> str:
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs if m.get("content"))


def sources(seed: int, scale: int):
    """name -> (domain, iterator of document strings)."""
    def fineweb():
        for r in parquet_rows("HuggingFaceFW/fineweb-edu", "data/CC-MAIN-2013-20/train-00000-of-00014.parquet",
                              ["text"], scale, seed):
            yield r["text"]

    def tulu():
        for r in parquet_rows("allenai/tulu-3-sft-mixture", "data/train-00001-of-00006.parquet",
                              ["messages"], scale, seed + 1):
            yield chat_text(r["messages"])

    def code():
        for r in code_rows(seed + 2, 6 * scale):
            yield r["content"]

    def spanish():
        for r in parquet_rows("HuggingFaceFW/fineweb-2", "data/spa_Latn/train/000_00003.parquet",
                              ["text"], scale, seed + 3):
            yield r["text"]

    def think():
        for r in parquet_rows("open-r1/OpenR1-Math-220k", "data/train-00003-of-00010.parquet",
                              ["problem", "generations"], scale, seed + 4):
            if r["generations"]:
                yield ("<|im_start|>user\n" + r["problem"] + "<|im_end|>\n<|im_start|>assistant\n"
                       + r["generations"][0])

    def chat():
        for r in parquet_rows("HuggingFaceH4/ultrachat_200k", "data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
                              ["messages"], scale, seed + 5):
            yield chat_text(r["messages"])

    return {"fineweb": ("en", fineweb), "tulu": ("en", tulu), "code": ("code", code),
            "es": ("es", spanish), "think": ("think", think), "chat": ("chat", chat)}


def grams(text: str, n: int = 8) -> set[int]:
    w = re.findall(r"\w+", text.lower())
    return {int.from_bytes(hashlib.blake2b(" ".join(w[i:i + n]).encode(), digest_size=8).digest(), "little")
            for i in range(max(0, len(w) - n + 1))}


PLAN = {"fineweb": 40, "tulu": 14, "code": 32, "es": 26, "think": 10, "chat": 6}   # = 128 chunks


def build_calib(enc, work: Path, ref: set[int]):
    ids_out, meta = [], []
    for name, (dom, it) in sources(seed=7, scale=1).items():
        need, got = PLAN[name], 0
        for doc in it():
            if got >= need:
                break
            ids = enc.encode(doc[:20000], allowed_special="all")
            if len(ids) < CHUNK:
                continue
            piece = ids[:CHUNK]
            g = grams(enc.decode(piece))
            if g and len(g & ref) / len(g) >= 0.02:
                continue
            ids_out.append(piece)
            meta.append(dom)
            got += 1
        log(f"calib {name}: {got}/{need}")
        assert got == need, (name, got)
    np.save(work / "calib_ids.npy", np.asarray(ids_out, dtype=np.int64))
    (work / "calib_meta.json").write_text(json.dumps(meta))


def build_freq(enc, work: Path, ref: set[int], target: int = 3_000_000):
    """Frequency corpus used to decide which teacher row wins each slot of a compact table."""
    quota = {"fineweb": 0.28, "tulu": 0.10, "code": 0.20, "es": 0.25, "think": 0.11, "chat": 0.06}
    docs, total = [], 0
    for name, (_, it) in sources(seed=101, scale=4).items():
        n = 0
        for doc in it():
            if n >= quota[name] * target:
                break
            ids = enc.encode(doc[:30000], allowed_special="all")
            g = grams(doc[:30000])
            if g and len(g & ref) / len(g) >= 0.02:
                continue
            docs.append(ids)
            n += len(ids)
        total += n
        log(f"freq {name}: {n} tokens")
    flat = np.concatenate([np.asarray(d + [248044], dtype=np.int64) for d in docs])
    np.save(work / "freq_ids.npy", flat)
    log(f"freq corpus: {flat.size} tokens")


def build_probes(enc, work: Path):
    probes = make_probes.build()
    rows, meta = [], []
    for p in probes:
        a = enc.encode(p["prompt"])
        b = enc.encode(p["prompt"] + p["answer"])
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        rows.append(b)
        meta.append({**p, "ans_start": k, "len": len(b)})
    width = max(len(r) for r in rows)
    pad = np.full((len(rows), width), 248044, dtype=np.int64)
    for i, r in enumerate(rows):
        pad[i, :len(r)] = r
    np.save(work / "probe_ids.npy", pad)
    (work / "probe_meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    log(f"probes: {len(rows)} x {width}")


# ------------------------------------------------------------------ PLE
class Hasher:
    """Row ids of Qwen4MoeTextNGramEmbedding.forward for any ngram_vocab_size_base, without its table."""

    def __init__(self, tc: dict, base: int):
        from transformers.models.qwen4_moe import modeling_qwen4_moe as M
        self.n = tc.get("ngram_size", 3)
        self.hpn = tc.get("heads_per_ngram", 8)
        self.eos = tc["eos_token_id"][0] if isinstance(tc["eos_token_id"], list) else tc["eos_token_id"]
        self.mult = M._build_layer_multipliers(tc["vocab_size"], self.n, 0, tc.get("seed", 1234))
        sizes = [M._find_nth_prime_after(base - 1, h + 1) for h in range((self.n - 1) * self.hpn)]
        self.sizes = torch.tensor(sizes)
        self.offs = torch.cumsum(self.sizes, 0) - self.sizes
        div = tc.get("make_ngram_vocab_size_divisible_by", 128)
        self.table_rows = -(-int(self.sizes.sum()) // div) * div
        self._shift = M.Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos

    @property
    def eos_token_id(self):
        return self.eos

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        hist = torch.cat([ids.new_full((ids.shape[0], self.n - 1), self.eos), ids], -1)
        sh = [self._shift(self, hist, s) for s in range(self.n)]
        out = []
        for ng in range(2, self.n + 1):
            st = (ng - 2) * self.hpn
            mix = sh[0] * self.mult[0]
            for p in range(1, ng):
                mix = torch.bitwise_xor(mix, sh[p] * self.mult[p])
            out.append(torch.remainder(mix.unsqueeze(-1), self.sizes[st:st + self.hpn].view(1, 1, -1))
                       + self.offs[st:st + self.hpn].view(1, 1, -1))
        return torch.cat(out, -1)[:, -ids.shape[1]:]


def check_hasher(tc: dict):
    """The hand-rolled hash must equal the official module (checked on a small table)."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    small = dict(tc, ngram_vocab_size_base=1009, split_ngram_parts=1)
    cfg = Qwen4MoeTextConfig(**small)
    mod = M.Qwen4MoeTextNGramEmbedding(cfg, 128, 1, 0)
    ids = torch.randint(0, 248000, (3, 64))
    ids[1, 10] = 248044
    h = Hasher(tc, 1009)
    rows = h(ids)
    mod.ngram_embedding.weight.data = torch.arange(mod.ngram_embedding.weight.shape[0]).float()[:, None].repeat(1, 8)
    ref = mod(ids, None)[..., ::8].long()
    assert torch.equal(ref, rows), "hash mismatch with the official module"
    assert mod.ngram_embedding.weight.shape[0] == h.table_rows
    log("hash check against transformers: OK")


def build_ple(enc, work: Path, repo: io35.Repo, tc: dict):
    check_hasher(tc)
    groups = {g: torch.from_numpy(np.load(work / f"{g}_ids.npy")).long()
              for g in ("calib", "heldout", "probe", "ood")}
    exact = Hasher(tc, tc["ngram_vocab_size_base"])
    rows = {g: exact(v).numpy() for g, v in groups.items()}
    for g, v in rows.items():
        np.save(work / f"ple_rows_{g}_exact.npy", v)

    # compact tables rebuilt from the frequency corpus: slot -> most frequent teacher row
    freq = torch.from_numpy(np.load(work / "freq_ids.npy")).long().view(1, -1)
    fr_exact = exact(freq).numpy().reshape(-1)
    stats = {}
    for tag, base in (("t74k", 74_000), ("t600k", 600_000), ("t5m", 5_000_000)):
        h = Hasher(tc, base)
        fr_slot = h(freq).numpy().reshape(-1)
        key = (fr_slot.astype(np.int64) << 28) | fr_exact.astype(np.int64)
        uniq, cnt = np.unique(key, return_counts=True)
        slot, row = uniq >> 28, uniq & ((1 << 28) - 1)
        order = np.lexsort((cnt, slot))
        slot, row = slot[order], row[order]
        last = np.r_[slot[1:] != slot[:-1], True]
        slot, row = slot[last], row[last]
        for g, v in groups.items():
            s = h(v).numpy()
            pos = np.clip(np.searchsorted(slot, s), 0, slot.size - 1)
            win = np.where(slot[pos] == s, row[pos], -1)          # -1 = empty slot -> zeros
            np.save(work / f"ple_rows_{g}_{tag}.npy", win)
            if g != "calib":
                stats.setdefault(tag, {})[g] = {"same_as_teacher": float((win == rows[g]).mean()),
                                                "empty": float((win < 0).mean())}
        stats[tag]["table_rows"] = h.table_rows
        stats[tag]["gib_bf16"] = round(h.table_rows * 128 * 2 / 2**30, 3)
        log(tag, stats[tag])
    (work / "ple_table_stats.json").write_text(json.dumps(stats, indent=1))

    need = np.unique(np.concatenate([np.load(p).reshape(-1) for p in work.glob("ple_rows_*.npy")]))
    need = need[need >= 0]
    log(f"teacher rows needed: {need.size}; streaming the n-gram table once")
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    shards = sorted((n for n in repo.tensors if n.startswith(prefix)), key=lambda n: int(n[len(prefix):].split(".")[0]))
    vec = np.zeros((need.size, 128), dtype=np.uint16)
    lo, seen, t0 = 0, 0, time.time()
    for i, name in enumerate(shards):
        n_rows = repo.tensors[name][4][0]
        a, b = np.searchsorted(need, (lo, lo + n_rows))
        if b > a:
            t = repo.fetch([name])[name]
            vec[a:b] = t[torch.from_numpy(need[a:b] - lo)].view(torch.int16).numpy().view(np.uint16)
            seen += b - a
        lo += n_rows
        if i % 16 == 15:
            log(f"  shard {i + 1}/{len(shards)} ({time.time() - t0:.0f}s)")
    assert seen == need.size, (seen, need.size)
    np.savez(work / "ple_vectors.npz", rows=need, vec=vec)

    for tag in ("v2-zero-train", "v3-healed"):
        mine = io35.Repo(MINE, work, revision=tag)
        names = [n for n in mine.tensors if n.endswith("ngram_embedding.shard_0.weight")
                 or n.endswith("ngram_embedding.weight")]
        assert len(names) == 1, names
        torch.save(mine.fetch(names)[names[0]].clone(), work / f"compact_{tag[:2]}.pt")
        log("compact table", tag, mine.tensors[names[0]][4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    enc = load_tokenizer(a.work)
    held = np.concatenate([np.load(ART / "eval_35b_heldout_ids.npy"), np.load(ART / "eval_en_extra_ids.npy")]).astype(np.int64)
    np.save(a.work / "heldout_ids.npy", held)
    ood = np.load(ART / "ood" / "ood_ids.npy").astype(np.int64)
    np.save(a.work / "ood_ids.npy", ood)
    ref = set().union(*(grams(enc.decode(r.tolist())) for r in held))
    calib = a.work / "calib_ids.npy"
    if calib.is_file():                  # the second text must not overlap the calibration either
        seen = set().union(*(grams(enc.decode(r.tolist())) for r in np.load(calib)))
        worst = max(len(g & seen) / max(len(g), 1) for g in (grams(enc.decode(r.tolist())) for r in ood))
        log(f"ood vs calibration: worst 8-gram overlap {worst:.2%}")
    if not (a.work / "calib_ids.npy").is_file():
        build_calib(enc, a.work, ref)
    if not (a.work / "freq_ids.npy").is_file():
        build_freq(enc, a.work, ref)
    build_probes(enc, a.work)
    repo = io35.Repo(SRC35, a.work)
    tc = json.loads(io35.get_file(f"{HF}/{SRC35}/resolve/main/config.json"))["text_config"]
    (a.work / "text_config.json").write_text(json.dumps(tc))
    build_ple(enc, a.work, repo, tc)
    log("data ready")


if __name__ == "__main__":
    main()
