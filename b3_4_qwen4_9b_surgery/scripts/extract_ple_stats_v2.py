#!/usr/bin/env python
"""Experiment 1 (0 EUR, no mirror): ONE sweep of the 128 teacher PLE shards accumulating per compact slot the statistics needed to build
alternative slot vectors offline.

Corpus = data_v2/ple_freq_v2.txt + data_v2/ple_facts_v2.txt. Every distinct (compact slot, teacher row) pair has a count c_i.
Per slot s with colliding teacher rows i (vectors v_i, BF16 -> fp32):
    S1[s]  = sum c_i   * v_i      sum_c[s]  = sum c_i
    S2[s]  = sum c_i^2 * v_i      sum_c2[s] = sum c_i^2
    max_c[s] = c_1 (winner), owner_row[s], T1[s] = v_1 (the current top-1 vector, BF16), n_pairs[s]
and the per-head global mean mu_h = (sum_s S1) / (sum_s sum_c) over the head's slots.
Variants A-D (mean, Bayesian shrinkage, sharp mean, dominance gating) are all functions of these arrays.

  python extract_ple_stats_v2.py --selftest      # accumulation math vs naive loops
  python extract_ple_stats_v2.py --resume        # full sweep (~2 h network-bound), checkpoint every --ckpt-every shards
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extract_ple_v2 as X  # noqa: E402  (sets env under .tmp; helpers: stream_shard, shard_table, head_layout, mixed_ids...)
import build_calib_corpus as BC  # noqa: E402

import numpy as np  # noqa: E402

ROOT, TMP = X.ROOT, X.TMP
DATA2 = ROOT / "data_v2"
OUT = TMP / "ple_stats_v2"
PADDED = 1185792
HD = X.HEAD_DIM
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)  # noqa: E731


def build_plan2() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    files = [DATA2 / "ple_freq_v2.txt", DATA2 / "ple_facts_v2.txt"]
    digest = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()
    pf = OUT / "plan2.npz"
    if pf.is_file():
        z = np.load(pf)
        if str(z["digest"]) == digest:
            return {k: z[k] for k in z.files}
    tok = BC.load_tokenizer()
    docs = []
    for f in files:
        docs += [d for d in f.read_text(encoding="utf-8").split(BC.SEP) if d.strip()]
    t0 = time.time()
    parts = []
    for d in docs:
        parts.append(np.asarray(BC.encode(tok, d), np.int64))
        parts.append(np.asarray([X.EOS], np.int64))
    stream = np.concatenate(parts)
    log(f"[plan2] docs={len(docs)} tokens={len(stream):,} ({time.time() - t0:.0f}s)")
    mult = X.layer_multipliers()
    o_primes, o_offs, _ = X.head_layout(X.ORIG_BASE)
    n_primes, n_offs, n_total = X.head_layout(X.NEW_BASE)
    mix2, mix3 = X.mixed_ids(stream, mult)
    S, R, C = [], [], []
    for h in range(X.N_HEADS):
        mix = mix2 if h < X.HEADS_PER_NGRAM else mix3
        u, cnt = np.unique(mix, return_counts=True)
        c, o = u % n_primes[h], u % o_primes[h]
        uk, inv = np.unique(c.astype(np.int64) * (1 << 24) + o, return_inverse=True)
        kc = np.bincount(inv, weights=cnt).astype(np.int64)
        S.append((uk >> 24) + n_offs[h]); R.append((uk & ((1 << 24) - 1)) + o_offs[h]); C.append(kc)
    slot, row, cnt = np.concatenate(S), np.concatenate(R), np.concatenate(C)
    del S, R, C, mix2, mix3, stream
    # winner per slot: highest count, ties -> lowest teacher row (same rule as v1)
    order = np.lexsort((row, -cnt, slot))
    first = np.r_[True, slot[order][1:] != slot[order][:-1]]
    win = order[first]
    is_owner = np.zeros(len(slot), bool); is_owner[win] = True
    owner_row = np.full(PADDED, -1, np.int64); owner_row[slot[win]] = row[win]
    max_c = np.zeros(PADDED, np.float64); max_c[slot[win]] = cnt[win]
    cf = cnt.astype(np.float64)
    sum_c = np.bincount(slot, weights=cf, minlength=PADDED)
    sum_c2 = np.bincount(slot, weights=cf * cf, minlength=PADDED)
    n_pairs = np.bincount(slot, minlength=PADDED).astype(np.int32)
    srt = np.argsort(row, kind="stable")
    plan = dict(pair_slot=slot[srt].astype(np.int32), pair_row=row[srt], pair_cnt=cnt[srt].astype(np.int64), pair_owner=is_owner[srt],
                owner_row=owner_row, max_c=max_c, sum_c=sum_c, sum_c2=sum_c2, n_pairs=n_pairs, n_offs=np.asarray(n_offs),
                n_primes=np.asarray(n_primes), digest=np.asarray(digest))
    np.savez(pf, **plan)
    log(f"[plan2] pares (slot,fila) = {len(slot):,}; slots con datos = {(sum_c > 0).sum():,}/{n_total:,}; "
        f"slots con colision (>=2 filas) = {(n_pairs >= 2).sum():,}; media de filas por slot = {n_pairs[:n_total].mean():.1f}")
    return plan


def accumulate(S1, S2, T1, slots, vec_u16, cnt, owner):
    """Add one batch of pairs. vec_u16: [n,128] BF16 bit patterns."""
    v = (vec_u16.astype(np.uint32) << 16).view(np.float32)
    c = cnt.astype(np.float32)[:, None]
    np.add.at(S1, slots, v * c)
    np.add.at(S2, slots, v * c * c)
    if owner.any():
        T1[slots[owner]] = vec_u16[owner]


def selftest() -> int:
    rng = np.random.default_rng(0)
    n, slots_n = 400, 30
    slots = rng.integers(0, slots_n, n).astype(np.int32)
    cnt = rng.integers(1, 50, n).astype(np.int64)
    vec = rng.integers(0x3C00, 0x4000, (n, HD)).astype(np.uint16)
    # owner = max count per slot
    owner = np.zeros(n, bool)
    for s in range(slots_n):
        idx = np.where(slots == s)[0]
        if len(idx):
            owner[idx[np.argmax(cnt[idx])]] = True
    S1 = np.zeros((slots_n, HD), np.float32); S2 = np.zeros_like(S1); T1 = np.zeros((slots_n, HD), np.uint16)
    half = n // 2
    accumulate(S1, S2, T1, slots[:half], vec[:half], cnt[:half], owner[:half])      # two batches == one pass
    accumulate(S1, S2, T1, slots[half:], vec[half:], cnt[half:], owner[half:])
    v = (vec.astype(np.uint32) << 16).view(np.float32)
    r1 = np.zeros((slots_n, HD)); r2 = np.zeros((slots_n, HD))
    for i in range(n):
        r1[slots[i]] += cnt[i] * v[i]; r2[slots[i]] += cnt[i] ** 2 * v[i]
    e1 = float(np.abs(S1 - r1).max() / np.abs(r1).max()); e2 = float(np.abs(S2 - r2).max() / np.abs(r2).max())
    ok_t1 = all((T1[slots[i]] == vec[i]).all() for i in range(n) if owner[i])
    log(f"selftest: err_rel S1={e1:.2e} S2={e2:.2e} | T1 ok={ok_t1}")
    ok = e1 < 1e-5 and e2 < 1e-5 and ok_t1
    log("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--chunk-mib", type=int, default=8)
    ap.add_argument("--ckpt-every", type=int, default=16)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    plan = build_plan2()
    OUT.mkdir(parents=True, exist_ok=True)
    pr, ps, pc, po = plan["pair_row"], plan["pair_slot"], plan["pair_cnt"], plan["pair_owner"]
    table = X.shard_table()
    S1 = np.zeros((PADDED, HD), np.float32); S2 = np.zeros_like(S1); T1 = np.zeros((PADDED, HD), np.uint16)
    done: list[int] = []
    ck = OUT / "acc.npz"
    if a.resume and ck.is_file():
        z = np.load(ck)
        S1[:], S2[:], T1[:], done = z["S1"], z["S2"], z["T1"], [int(k) for k in z["done"]]
        log(f"reanudando: {len(done)}/128 shards ya acumulados")
    elif ck.is_file() and not a.resume:
        raise SystemExit("hay un checkpoint; usa --resume")
    todo = [k for k in range(X.N_SHARDS) if k not in set(done)]
    with X._KeepAwake():
        for n_done, k in enumerate(todo, 1):
            t0 = time.time()
            lo, hi = np.searchsorted(pr, [k * X.SHARD_ROWS, (k + 1) * X.SHARD_ROWS])
            rows_g = pr[lo:hi]
            need_local = np.unique(rows_g - k * X.SHARD_ROWS)
            fn, b, e = table[k]
            rows, vecs, retries = X.stream_shard(k, fn, b, e, need_local, a.chunk_mib * 2**20, workers=a.workers)
            assert rows.size == need_local.size
            pos = np.searchsorted(rows, rows_g - k * X.SHARD_ROWS)
            accumulate(S1, S2, T1, ps[lo:hi], vecs[pos], pc[lo:hi], po[lo:hi])
            done.append(k)
            log(f"shard {len(done):3d}/128 (#{k:03d}) | {time.time() - t0:5.1f}s | pares={hi - lo:,} filas={need_local.size:,} | retries={retries}")
            if n_done % a.ckpt_every == 0 and len(done) < X.N_SHARDS:
                tmp = OUT / "acc.part.npz"
                np.savez(tmp, S1=S1, S2=S2, T1=T1, done=np.asarray(sorted(done)))
                os.replace(tmp, ck)
                log(f"checkpoint ({len(done)} shards)")
    assert len(done) == X.N_SHARDS
    n_primes, n_offs = plan["n_primes"], plan["n_offs"]
    mu = np.stack([S1[n_offs[h]:n_offs[h] + n_primes[h]].astype(np.float64).sum(0) /
                   max(plan["sum_c"][n_offs[h]:n_offs[h] + n_primes[h]].sum(), 1.0) for h in range(X.N_HEADS)])
    tmpf = OUT / "final.part.npz"
    np.savez(tmpf, S1=S1, S2=S2, T1=T1, sum_c=plan["sum_c"], sum_c2=plan["sum_c2"], max_c=plan["max_c"], n_pairs=plan["n_pairs"],
             owner_row=plan["owner_row"], mu_h=mu.astype(np.float32), n_offs=n_offs, n_primes=n_primes)
    os.replace(tmpf, OUT / "final.npz")
    ck.unlink(missing_ok=True)
    # sanity: T1 must equal the current v2 compact table wherever the winner is the same row (tables differ because the corpus grew)
    base = np.fromfile(TMP / "ple_compact_v2_bf16.bin", dtype=np.uint16).reshape(PADDED, HD)
    same = float(((T1 == base).all(1) & (plan["sum_c"] > 0)).sum() / max((plan["sum_c"] > 0).sum(), 1))
    log(f"FINAL guardado ({(OUT / 'final.npz').stat().st_size / 2**30:.2f} GiB); T1 coincide con la tabla v2 actual en {100 * same:.1f}% de los slots (el resto cambia por el corpus ampliado)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
