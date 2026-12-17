#!/usr/bin/env python
"""[v2: data_v2 corpus + held-out rows; outputs *_v2] Phase 1: stream the 128 contiguous PLE shards of Qwen/Qwen4-35B-A3B (in memory, zero full-shard files on disk)
and extract (a) the compact [1185792,128] BF16 table for ngram_vocab_size_base=74000 and (b) the exact teacher
mini-map for router_calib.txt.

Usage (batched, resumable):
    python scripts/extract_ple_bf16.py --max-shards 32 --resume      # repeat until 128/128
    python scripts/extract_ple_bf16.py --finalize-only               # (auto-run when 128/128 are done)

Design
  * Hash = exact Qwen4MoeTextNGramEmbedding hash (splitmix64 multipliers, eos-reset shifts, xor, % P_h + off_h).
  * Teacher row (35B, base 10,000,000) and compact slot (9B, base 74000) are computed from the SAME mixed id.
    Collisions modulo P_h inside a compact slot are resolved by the highest corpus frequency of the (slot, teacher row)
    pair (ties -> lowest teacher row). Slots never hit + padding rows 1185514..1185791 stay BF16 zeros.
  * One sequential HTTP stream per shard (single Range request, 8-16 MiB chunks, resumed from the last chunk on error).
    Only the needed rows are kept; per-shard checkpoint = small npz in .tmp/ple_stream_ckpt/.
  * Weights are never converted: raw uint16 BF16 bit patterns are copied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / ".tmp"
DATA = ROOT / "data_v2"
ART = ROOT / "artifacts"
EVAL_FILES = [ART / "eval_35b_heldout_ids.npy", ART / "eval_en_extra_ids.npy"]
CKPT = TMP / "ple_stream_ckpt_v2"
# B3.5: entradas y shards compartidos configurables (por defecto, las de b3_4)
CORPUS_F = DATA / "ple_freq_v2.txt"
CALIB_F = DATA / "router_calib_v2_ids.npy"
SHARD_DIR: Path | None = None      # None = CKPT (b3_4); el barrido multi-base comparte un solo directorio de shards
for _k, _v in (("HF_HOME", TMP / "hf_cache"), ("HUGGINGFACE_HUB_CACHE", TMP / "hf_cache"), ("TMP", TMP),
               ("TEMP", TMP), ("TMPDIR", TMP)):
    os.environ[_k] = str(_v)
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO_ID = "Qwen/Qwen4-35B-A3B"
SEED = 1234
EOS = 248044
UNIGRAM_VOCAB = 248320
NGRAM = 3
HEADS_PER_NGRAM = 8
N_HEADS = 16
HEAD_DIM = 128
ROW_BYTES = HEAD_DIM * 2
ORIG_BASE = 10_000_000
NEW_BASE = 74_000          # base POR CABEZA (head_layout crea 16 primos >= base); b3_4 = 74k
DEFAULT_BASE = NEW_BASE
TAU = 1                    # minimo de apariciones en el corpus para llenar un slot compacto; 1 = b3_4
DIVISOR = 512
N_SHARDS = 128
SHARD_ROWS = 1_250_028
SHARD_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight"
MIN_FREE_GIB = 26.0
M64 = (1 << 64) - 1


# ------------------------------------------------------------------ hash / layout
def splitmix64(v: int) -> int:
    v = (v + 0x9E3779B97F4A7C15) & M64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & M64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & M64
    return (v ^ (v >> 31)) & M64


def layer_multipliers(vocab=UNIGRAM_VOCAB, n=NGRAM, ple_idx=0, seed=SEED) -> list[int]:
    half = max(1, ((1 << 63) - 1) // max(vocab, 1) // 2)
    base = seed + 10007 * ple_idx
    return [2 * (splitmix64((base + 0x9E3779B97F4A7C15 * (i + 1)) & M64) % half) + 1 for i in range(n)]


def is_prime(n: int) -> bool:  # deterministic Miller-Rabin (valid < 3.3e24)
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def head_layout(base: int, n_heads: int = N_HEADS):
    primes, offs, acc, p = [], [], 0, base - 1
    for _ in range(n_heads):
        p += 1
        while not is_prime(p):
            p += 1
        primes.append(p)
        offs.append(acc)
        acc += p
    return primes, offs, acc


def mixed_ids(ids: np.ndarray, mult: list[int]):
    """Exact port of Qwen4MoeTextNGramEmbedding.forward for ONE sequence (context pre-filled with EOS).
    Returns (mix_bigram, mix_trigram) int64 arrays aligned with `ids`."""
    ids = ids.astype(np.int64)
    hist = np.concatenate([np.full(NGRAM - 1, EOS, np.int64), ids])
    pos = np.arange(len(hist), dtype=np.int64)
    eos_pos = np.where(hist == EOS, pos, -1)
    incl = np.maximum.accumulate(eos_pos)
    prev = np.concatenate([[-1], incl[:-1]])
    pis = pos - (prev + 1)
    sh = [hist]
    for s in range(1, NGRAM):
        src = pos - s
        valid = (pis >= s) & (src >= 0)
        sh.append(np.where(valid, hist[np.clip(src, 0, None)], EOS))
    m = [np.int64(x) for x in mult]
    mix2 = (sh[0] * m[0]) ^ (sh[1] * m[1])
    mix3 = mix2 ^ (sh[2] * m[2])
    return mix2[NGRAM - 1:], mix3[NGRAM - 1:]


def head_ids(mix2, mix3, primes, offs):
    """-> int64 [N,16] = (mix % P_h) + off_h  (heads 0..7 bigram, 8..15 trigram)."""
    cols = []
    for h in range(N_HEADS):
        mix = mix2 if h < HEADS_PER_NGRAM else mix3
        cols.append(mix % primes[h] + offs[h])
    return np.stack(cols, axis=1)


# ------------------------------------------------------------------ corpus / plan
def tokenize_corpus(path: Path, cache: Path) -> list[np.ndarray]:
    """Tokeniza el corpus (documentos separados por SEP). Con un corpus distinto del de b3_4 guarda una caché por sha256 en
    `cache` para que el barrido multi-base no lo retokenice en cada configuración."""
    from build_calib_corpus import encode, load_tokenizer, SEP
    raw = path.read_bytes()
    cf = None
    if path != DATA / "ple_freq_v2.txt":
        cf = Path(cache) / f"tok_{hashlib.sha256(raw).hexdigest()[:16]}.npz"
        if cf.is_file():
            z = np.load(cf)
            return np.split(z["ids"], z["cuts"])
    tok = load_tokenizer()
    docs = [np.asarray(encode(tok, d), dtype=np.int64) for d in raw.decode("utf-8").split(SEP) if d.strip()]
    if cf is not None:
        Path(cache).mkdir(parents=True, exist_ok=True)
        cuts = np.cumsum([len(d) for d in docs])[:-1]
        np.savez(cf, ids=np.concatenate(docs), cuts=cuts)
    return docs


def configure(base: int = DEFAULT_BASE, tau: int = 1) -> None:
    """Fija base por cabeza y tau (B3.5). Los valores por defecto reproducen b3_4 bit a bit (mismas rutas y asserts)."""
    global NEW_BASE, TAU, CKPT
    if base < 2 or tau < 1:
        raise ValueError(f"base>=2 y tau>=1 (base={base}, tau={tau})")
    NEW_BASE, TAU = int(base), int(tau)
    CKPT = TMP / ("ple_stream_ckpt_v2" + out_suffix())


def is_default() -> bool:
    return NEW_BASE == DEFAULT_BASE and TAU == 1 and CORPUS_F == DATA / "ple_freq_v2.txt"


def out_suffix() -> str:
    """'' solo para la configuración de b3_4; con otro corpus (B3.5) siempre lleva base y tau, y el prefijo 'l' (ladder)."""
    if is_default():
        return ""
    return ("_l" if CORPUS_F != DATA / "ple_freq_v2.txt" else "") + f"_b{NEW_BASE}_t{TAU}"


def pick_slots(mix: np.ndarray, n_prime: int, o_prime: int, tau: int = 1):
    """Para una cabeza: (slot compacto, fila teacher elegida, apariciones por slot, apariciones de cada ganador elegido).
    El slot se llena con la fila teacher mas frecuente que cae en el (empate: fila menor) solo si count(slot, ganador) >= tau
    (no la suma total del slot). tau=1 = b3_4."""
    u, cnt = np.unique(mix, return_counts=True)
    c = u % n_prime
    o = u % o_prime
    key = c.astype(np.int64) * (1 << 24) + o
    uk, inv = np.unique(key, return_inverse=True)
    kc = np.bincount(inv, weights=cnt).astype(np.int64)
    kc_c, kc_o = uk >> 24, uk & ((1 << 24) - 1)
    order = np.lexsort((kc_o, -kc, kc_c))  # slot asc, count desc, teacher row asc
    first = np.unique(kc_c[order], return_index=True)[1]
    pick = order[first]
    occupied_winners = kc[pick]
    pick = pick[kc[pick] >= tau]
    tot = np.bincount(kc_c, weights=kc, minlength=n_prime).astype(np.int64)
    pick_slots.last_all_winner_counts = occupied_winners      # para el informe (incluye slots que tau deja vacios)
    return kc_c[pick], kc_o[pick], tot, kc[pick]


def build_plan(force: bool = False) -> dict:
    CKPT.mkdir(parents=True, exist_ok=True)
    plan_f = CKPT / "plan.npz"
    corpus_f = CORPUS_F
    calib_f = CALIB_F
    digest = hashlib.sha256(corpus_f.read_bytes() + calib_f.read_bytes() + b"".join(p.read_bytes() for p in EVAL_FILES)).hexdigest()
    if plan_f.is_file() and not force:
        z = np.load(plan_f, allow_pickle=False)
        if str(z["digest"]) == digest:
            return {k: z[k] for k in z.files}
        raise SystemExit("plan digest mismatch: corpus changed; delete .tmp/ple_stream_ckpt/ to re-plan.")

    mult = layer_multipliers()
    o_primes, o_offs, o_total = head_layout(ORIG_BASE)
    n_primes, n_offs, n_total = head_layout(NEW_BASE)
    audit = json.loads((ROOT / "contract_audit.json").read_text(encoding="utf-8"))["config_contract"]["ple_compact_layout"]
    padded = -(-n_total // DIVISOR) * DIVISOR
    if NEW_BASE == DEFAULT_BASE:
        assert n_primes == audit["head_vocab_sizes"] and n_offs == audit["head_offsets"], "compact layout != contract_audit"
        assert (n_total, padded) == (audit["raw_rows"], audit["padded_rows"]) == (1185514, 1185792)

    t0 = time.time()
    docs = tokenize_corpus(corpus_f, SHARD_DIR or CKPT)
    n_tok = sum(len(d) for d in docs)
    print(f"[plan] corpus docs={len(docs)} tokens={n_tok} ({time.time()-t0:.0f}s)", flush=True)
    # one stream: docs separated by EOS (identical to per-doc sequences with EOS context)
    parts = []
    for d in docs:
        parts.append(d)
        parts.append(np.asarray([EOS], np.int64))
    stream = np.concatenate(parts)
    mix2, mix3 = mixed_ids(stream, mult)
    purity_stats = []
    sel = np.full(padded, -1, np.int64)
    hits = np.zeros(padded, np.int64)
    for h in range(N_HEADS):
        mix = mix2 if h < HEADS_PER_NGRAM else mix3
        pc, po, tot, wc = pick_slots(mix, n_primes[h], o_primes[h], TAU)
        sel[pc + n_offs[h]] = po + o_offs[h]
        occ = int((tot > 0).sum())
        win_all = int(pick_slots.last_all_winner_counts.sum())
        purity_stats.append((occ, int(pc.size), int(tot.sum()), win_all, int(wc.sum()),
                             float(np.mean(pick_slots.last_all_winner_counts / tot[tot > 0])) if occ else 0.0))
        hits[n_offs[h]:n_offs[h] + n_primes[h]] = tot
    assert (sel[n_total:] == -1).all()

    calib_ids = np.load(calib_f).astype(np.int64)
    cal_orig = np.zeros((calib_ids.shape[0], calib_ids.shape[1], N_HEADS), np.int64)
    cal_comp = np.zeros_like(cal_orig)
    for i, row in enumerate(calib_ids):
        a, b = mixed_ids(row, mult)
        cal_orig[i] = head_ids(a, b, o_primes, o_offs)
        cal_comp[i] = head_ids(a, b, n_primes, n_offs)
    eval_ids = np.concatenate([np.load(p).astype(np.int64) for p in EVAL_FILES])  # held-out: 8 base + 8 EN extra
    eval_orig = np.zeros((eval_ids.shape[0], eval_ids.shape[1], N_HEADS), np.int64)
    eval_comp = np.zeros_like(eval_orig)
    for i, row in enumerate(eval_ids):
        a, b = mixed_ids(row, mult)
        eval_orig[i] = head_ids(a, b, o_primes, o_offs)
        eval_comp[i] = head_ids(a, b, n_primes, n_offs)
    plan = dict(sel=sel, hits=hits, cal_orig=cal_orig, cal_comp=cal_comp, eval_orig=eval_orig, eval_comp=eval_comp,
                digest=np.asarray(digest), base=np.asarray(NEW_BASE), tau=np.asarray(TAU),
                mult=np.asarray(mult, np.int64), o_primes=np.asarray(o_primes), o_offs=np.asarray(o_offs),
                n_primes=np.asarray(n_primes), n_offs=np.asarray(n_offs))
    np.savez(plan_f, **plan)
    filled = int((sel >= 0).sum())
    occ_t, fill_t, occ_n, win_n, kept_n = (sum(x[i] for x in purity_stats) for i in range(5))
    purity = {
        "slots_occupied_raw": occ_t, "slots_filled_pct_of_raw": round(100 * fill_t / n_total, 3),
        "slots_filled_pct_of_occupied": round(100 * fill_t / max(occ_t, 1), 3),
        "slots_dropped_by_tau": occ_t - fill_t,
        "winner_purity_token_weighted": round(win_n / max(occ_n, 1), 5),      # apariciones del ganador / del slot
        "winner_purity_mean_per_slot": round(float(np.average([x[5] for x in purity_stats], weights=[x[0] for x in purity_stats])), 5),
        "corpus_occurrences_served_exactly_pct": round(100 * kept_n / max(occ_n, 1), 3),
    }
    rep = {"base_per_head": NEW_BASE, "tau": TAU, **purity, "corpus_tokens": int(n_tok), "slots_total_raw": n_total, "slots_filled": filled,
           "slots_empty_raw": n_total - filled, "fill_ratio": round(filled / n_total, 4),
           "calib_unique_teacher_rows": int(np.unique(cal_orig).size),
           "calib_rows_covered_by_chosen_teacher_row": float((np.isin(cal_comp, np.nonzero(sel >= 0)[0])).mean())}
    (CKPT / "plan_report.json").write_text(json.dumps(rep, indent=1))
    print("[plan]", rep, flush=True)
    return plan


# ------------------------------------------------------------------ HTTP streaming (hardened)
import ctypes  # noqa: E402
import random  # noqa: E402
import requests  # noqa: E402

os.environ["HF_HUB_CACHE"] = str(TMP / "hf_cache")


class _KeepAwake:
    """Prevent Windows sleep/standby while streaming without requiring admin rights."""

    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    def __enter__(self):
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED)
            except Exception:
                pass
        return self

    def __exit__(self, *args):
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)
            except Exception:
                pass


def _make_session() -> requests.Session:
    s = requests.Session()
    token = os.environ.get("HF_TOKEN", "").strip()
    headers = {"User-Agent": "qwen4-9b-surgery/2.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    s.headers.update(headers)
    return s


def _parse_retry_after(hdr_val: str | None) -> float:
    if not hdr_val:
        return 0.0
    try:
        return max(0.0, float(hdr_val))
    except ValueError:
        return 0.0


def _valid_shard_npz(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            r, v = z["rows"], z["vecs"]
            return (
                r.ndim == 1
                and v.ndim == 2
                and v.shape == (r.shape[0], HEAD_DIM)
                and v.dtype == np.uint16
            )
    except Exception:
        return False


def shard_table() -> dict[int, tuple[str, int, int]]:
    """shard k -> (safetensors file, absolute begin offset, absolute end offset), derived from the cached headers."""
    f = CKPT / "shard_table.json"
    if f.is_file():
        return {int(k): tuple(v) for k, v in json.loads(f.read_text()).items()}
    import _surgery_io as IO
    flat = IO.flat_index(IO.load_headers())
    table = {}
    for k in range(N_SHARDS):
        sf, a, b = IO.tensor_abs(flat, SHARD_PREFIX.format(k=k))
        assert b - a == SHARD_ROWS * ROW_BYTES, (k, b - a)
        table[k] = (sf, a, b)
    f.write_text(json.dumps(table))
    return table


def _fetch_range_chunk(
    sess_box: list[requests.Session],
    url: str,
    byte_a: int,
    byte_b: int,
    expected_len: int,
    shard_k: int,
    row_start: int,
) -> tuple[bytes, int]:
    """Fetch one bounded HTTP Range chunk [byte_a, byte_b] with (15s, 45s) timeout & 45s progress watchdog."""
    retries_used = 0
    for attempt in range(8):
        resp = None
        try:
            resp = sess_box[0].get(
                url,
                headers={"Range": f"bytes={byte_a}-{byte_b}"},
                stream=True,
                timeout=(15, 45),
            )
            if resp.status_code == 429:
                ra = _parse_retry_after(resp.headers.get("Retry-After"))
                resp.close()
                raise requests.HTTPError(f"HTTP 429 Retry-After={ra}", response=resp)
            if resp.status_code not in (200, 206):
                code = resp.status_code
                resp.close()
                raise requests.HTTPError(f"HTTP {code}", response=resp)

            buf = bytearray(expected_len)
            mv = memoryview(buf)
            got = 0
            chunk_start = time.monotonic()
            last_progress = chunk_start
            for piece in resp.iter_content(chunk_size=262_144):
                now = time.monotonic()
                if now - chunk_start > 180.0:
                    raise TimeoutError("Chunk wall deadline >180s")
                if not piece:
                    if now - last_progress > 45.0:
                        raise TimeoutError("Zero-byte stream stall >45s")
                    continue
                end_pos = got + len(piece)
                if end_pos > expected_len:
                    raise ValueError(f"Overread {end_pos} > {expected_len}")
                mv[got:end_pos] = piece
                got = end_pos
                last_progress = now
            resp.close()
            resp = None
            if got != expected_len:
                raise ConnectionError(f"Short read {got}/{expected_len} bytes")
            return bytes(buf), retries_used
        except Exception as exc:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
            retries_used += 1
            if attempt >= 7:
                raise RuntimeError(f"shard {shard_k} row {row_start} failed after 8 attempts: {exc}") from exc
            try:
                sess_box[0].close()
            except Exception:
                pass
            sess_box[0] = _make_session()
            ra = 0.0
            if isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code == 429:
                ra = _parse_retry_after(exc.response.headers.get("Retry-After"))
            backoff = min(60.0, max(ra, (2.0**attempt) + random.uniform(0.2, 1.5)))
            print(
                f"  [retry {attempt + 1}/8] shard {shard_k} row {row_start}: {type(exc).__name__} ({exc}) -> sleep {backoff:.1f}s",
                flush=True,
            )
            time.sleep(backoff)
    raise AssertionError("unreachable")


def stream_shard(
    k: int, fn: str, begin: int, end: int, need_local: np.ndarray, chunk_bytes: int, workers: int = 3
):
    """Stream one 320 MB shard via bounded 8-16 MiB Range requests across `workers` threads."""
    import concurrent.futures

    url = f"https://huggingface.co/{REPO_ID}/resolve/main/{fn}"
    rows_per_chunk = chunk_bytes // ROW_BYTES
    jobs: list[tuple[int, int, int, int, int]] = []
    row = 0
    idx = 0
    while row < SHARD_ROWS:
        n_rows = min(rows_per_chunk, SHARD_ROWS - row)
        n_bytes = n_rows * ROW_BYTES
        a = begin + row * ROW_BYTES
        b = a + n_bytes - 1
        jobs.append((idx, row, n_rows, a, b))
        row += n_rows
        idx += 1

    def _run_job(job: tuple[int, int, int, int, int]):
        j_idx, j_row, n_rows, a, b = job
        lo, hi = np.searchsorted(need_local, [j_row, j_row + n_rows])
        sess_box = [_make_session()]
        try:
            raw_bytes, r_cnt = _fetch_range_chunk(sess_box, url, a, b, n_rows * ROW_BYTES, k, j_row)
            if hi > lo:
                arr = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(n_rows, HEAD_DIM)
                loc = need_local[lo:hi]
                return j_idx, loc, arr[loc - j_row].copy(), r_cnt
            return j_idx, None, None, r_cnt
        finally:
            try:
                sess_box[0].close()
            except Exception:
                pass

    results: list[tuple[int, np.ndarray | None, np.ndarray | None, int]] = []
    if workers <= 1:
        for job in jobs:
            results.append(_run_job(job))
            time.sleep(0.02)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_run_job, jobs))

    results.sort(key=lambda x: x[0])
    kept_r = [r[1] for r in results if r[1] is not None]
    kept_v = [r[2] for r in results if r[2] is not None]
    total_retries = sum(r[3] for r in results)
    if kept_r:
        return np.concatenate(kept_r), np.concatenate(kept_v), total_retries
    return np.zeros(0, np.int64), np.zeros((0, HEAD_DIM), np.uint16), total_retries


# ------------------------------------------------------------------ finalize
def finalize(plan: dict) -> dict:
    sel, cal_orig, cal_comp = plan["sel"], plan["cal_orig"], plan["cal_comp"]
    padded = sel.shape[0]
    n_total = int(plan["n_offs"][-1] + plan["n_primes"][-1])
    bin_f = TMP / f"ple_compact_v2{out_suffix()}_bf16.bin"
    mm = np.memmap(bin_f, dtype=np.uint16, mode="w+", shape=(padded, HEAD_DIM))
    mm[:] = 0
    mini_rows = np.unique(np.concatenate([cal_orig.ravel(), plan["eval_orig"].ravel()]))
    mini_vecs = np.zeros((mini_rows.size, HEAD_DIM), np.uint16)
    mini_seen = np.zeros(mini_rows.size, bool)
    filled = np.zeros(padded, bool)
    for k in range(N_SHARDS):
        z = np.load((SHARD_DIR or CKPT) / f"shard_{k:03d}.npz")
        lr, vv = z["rows"], z["vecs"]
        base = k * SHARD_ROWS
        slots = np.nonzero((sel >= base) & (sel < base + SHARD_ROWS))[0]
        if slots.size:
            pos = np.searchsorted(lr, sel[slots] - base)
            assert (lr[pos] == sel[slots] - base).all(), f"shard {k}: missing rows"
            mm[slots] = vv[pos]
            filled[slots] = True
        m = (mini_rows >= base) & (mini_rows < base + SHARD_ROWS)
        if m.any():
            idx = np.nonzero(m)[0]
            pos = np.searchsorted(lr, mini_rows[idx] - base)
            assert (lr[pos] == mini_rows[idx] - base).all(), f"shard {k}: missing calib rows"
            mini_vecs[idx] = vv[pos]
            mini_seen[idx] = True
    assert mini_seen.all(), "calib rows missing"
    mm.flush()
    # Por bloques: con 24 M filas (base 1,5 M) el array booleano completo no cabe en 16 GB de RAM (noche B3.5, 2026-12-17).
    nz = np.zeros(padded, bool)
    nan_inf = 0
    for r0 in range(0, padded, 1 << 21):
        blk = np.asarray(mm[r0:r0 + (1 << 21)])
        nz[r0:r0 + blk.shape[0]] = (blk != 0).any(axis=1)
        nan_inf += int(((blk & 0x7F80) == 0x7F80).any(axis=1).sum())
        del blk
    import torch
    mini = {
        "orig_rows": torch.from_numpy(mini_rows),
        "vectors": torch.from_numpy(mini_vecs.view(np.int16)).view(torch.bfloat16),
        "calib_teacher_ids": torch.from_numpy(cal_orig),     # [64,512,16] rows of the 35B table
        "calib_compact_ids": torch.from_numpy(cal_comp),     # [64,512,16] rows of the 9B compact table
        "calib_input_ids": torch.from_numpy(np.load(CALIB_F)),
        "eval_teacher_ids": torch.from_numpy(plan["eval_orig"]),   # [16,256,16] rows of the 35B table (8 base + 8 EN extra)
        "eval_compact_ids": torch.from_numpy(plan["eval_comp"]),
        "eval_input_ids": torch.from_numpy(np.concatenate([np.load(p).astype(np.int64) for p in EVAL_FILES])),
        "layer_multipliers": torch.from_numpy(plan["mult"]),
        "teacher_head_vocab_sizes": torch.from_numpy(plan["o_primes"]),
        "teacher_head_offsets": torch.from_numpy(plan["o_offs"]),
        "head_vocab_sizes": torch.from_numpy(plan["n_primes"]),
        "head_offsets": torch.from_numpy(plan["n_offs"]),
        "eos_token_id": EOS, "dtype": "bfloat16",
    }
    torch.save(mini, TMP / f"ple_calib_minimap_v2{out_suffix()}.pt")
    (TMP / f"_ple_tmp{out_suffix()}.npy").unlink(missing_ok=True)
    pad_zero = not nz[n_total:].any()
    rep = {
        "compact_bin": str(bin_f.relative_to(ROOT)), "compact_bytes": bin_f.stat().st_size,
        "shape": [padded, HEAD_DIM], "rows_nonzero": int(nz.sum()), "rows_filled_from_teacher": int(filled.sum()),
        "rows_raw": n_total, "raw_row_coverage": round(float(nz[:n_total].sum()) / n_total, 4),
        "padding_rows_all_zero": bool(pad_zero),
        "minimap_unique_rows": int(mini_rows.size), "minimap_bytes": (TMP / f"ple_calib_minimap_v2{out_suffix()}.pt").stat().st_size,
        "nan_inf_rows_in_compact": nan_inf,
    }
    (TMP / f"ple_extract_report_v2{out_suffix()}.json").write_text(json.dumps(rep, indent=1))
    print("[finalize]", json.dumps(rep), flush=True)
    assert pad_zero and rep["compact_bytes"] == padded * ROW_BYTES
    if NEW_BASE == DEFAULT_BASE:
        assert rep["compact_bytes"] == 303_562_752
    return rep


def free_gib() -> float:
    return shutil.disk_usage(ROOT).free / 2**30


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-shards", type=int, default=32)
    ap.add_argument("--until-done", action="store_true", help="Stream all remaining shards cleanly in one call")
    ap.add_argument("--chunk-mib", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--finalize-only", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--replan", action="store_true")
    ap.add_argument("--base", type=int, default=DEFAULT_BASE, help="base POR CABEZA (16 primos >= base); 74000 = b3_4")
    ap.add_argument("--tau", type=int, default=1, help="apariciones minimas para llenar un slot; 1 = b3_4")
    a = ap.parse_args()
    configure(a.base, a.tau)
    assert 8 <= a.chunk_mib <= 16, "chunk must be 8-16 MiB"
    hf_ok = bool(os.environ.get("HF_TOKEN", "").strip())
    if not hf_ok:
        print("[WARN] HF_TOKEN not set in environment; Hugging Face CDN throttling/429 risk is higher.", flush=True)
    fg = free_gib()
    print(f"[disk] D: free {fg:.2f} GiB | HF_TOKEN_present={hf_ok}", flush=True)
    if fg < MIN_FREE_GIB:
        raise SystemExit(f"DISK_MARGIN_PAUSE free_gib={fg:.2f} < {MIN_FREE_GIB}")
    CKPT.mkdir(parents=True, exist_ok=True)
    plan = build_plan(a.replan)
    if a.plan_only:
        return

    with _KeepAwake():
        valid_done = []
        corrupt = []
        for k in range(N_SHARDS):
            p = CKPT / f"shard_{k:03d}.npz"
            if p.exists():
                if _valid_shard_npz(p):
                    valid_done.append(k)
                else:
                    corrupt.append(k)
        if corrupt:
            print(f"[resume] Detected {len(corrupt)} corrupt/truncated shards {corrupt}; removing only those.", flush=True)
            for k in corrupt:
                (CKPT / f"shard_{k:03d}.npz").unlink(missing_ok=True)

        if valid_done and not a.resume and not a.finalize_only:
            raise SystemExit(f"{len(valid_done)} shards already checkpointed; pass --resume.")

        if not a.finalize_only:
            table = shard_table()
            sel, cal = plan["sel"], plan["cal_orig"]
            need_all = np.unique(np.concatenate([sel[sel >= 0], cal.ravel(), plan["eval_orig"].ravel()]))
            done_set = set(valid_done)
            todo = [k for k in range(N_SHARDS) if k not in done_set]
            if not a.until_done:
                todo = todo[: a.max_shards]
            for k in todo:
                t0 = time.time()
                lo, hi = np.searchsorted(need_all, [k * SHARD_ROWS, (k + 1) * SHARD_ROWS])
                need_local = need_all[lo:hi] - k * SHARD_ROWS
                fn, b, e = table[k]
                rows, vecs, retries = stream_shard(k, fn, b, e, need_local, a.chunk_mib * 2**20, workers=a.workers)
                assert rows.size == need_local.size
                final_p = CKPT / f"shard_{k:03d}.npz"
                tmpf = CKPT / f"shard_{k:03d}.npz.tmp"
                with open(tmpf, "wb") as fh:
                    np.savez(fh, rows=rows, vecs=vecs)
                os.replace(tmpf, final_p)
                sz_mb = final_p.stat().st_size / 1e6
                dt_s = time.time() - t0
                sp = SHARD_ROWS * ROW_BYTES / 1e6 / max(dt_s, 0.01)
                done_now = len([i for i in range(N_SHARDS) if (CKPT / f"shard_{i:03d}.npz").is_file()])
                (CKPT / "progress.json").write_text(json.dumps({"done": done_now, "total": N_SHARDS}))
                ts = time.strftime("%H:%M:%S")
                print(
                    f"[{ts}] shard {done_now:3d}/{N_SHARDS} (#{k:03d}) | {dt_s:5.1f}s ({sp:5.1f} MB/s) "
                    f"| rows={rows.size} | {sz_mb:.2f} MB | retries={retries} | D_free={free_gib():.2f} GiB",
                    flush=True,
                )
        done = [k for k in range(N_SHARDS) if (CKPT / f"shard_{k:03d}.npz").is_file()]
        (CKPT / "progress.json").write_text(json.dumps({"done": len(done), "total": N_SHARDS}))
        print(f"[progress] {len(done)}/{N_SHARDS} shards", flush=True)
        if len(done) == N_SHARDS:
            finalize(plan)


if __name__ == "__main__":
    main()
