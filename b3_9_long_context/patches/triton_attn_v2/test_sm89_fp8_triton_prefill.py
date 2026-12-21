# SPDX-License-Identifier: Apache-2.0
"""Correctness + timing test for the SM89 FP8-KV prefill paths of the patched
vllm/v1/attention/backends/flashinfer.py (vllm_attn_longctx).

Run on an sm_89 GPU with the patched file installed:
    python test_sm89_fp8_triton_prefill.py
    SKIP_LONG=1 python test_sm89_fp8_triton_prefill.py   # skip 80k/128k
    SWEEP=1 ...   # sweep SWEEP_CFGS at 80k/128k: regs/spills/smem/ms, BEST_CFG

Paths, all against the SAME fp32 reference (TF32 off):
  tri   : sm89_fp8kv_paged_prefill, bf16 QK^T, bf16 P.V (Triton, paged fp8)
  tri8  : sm89_fp8kv_paged_prefill, fp8 e4m3 QK^T (Q per-row scale), bf16 P.V
  new   : v2 dequant ragged + FA2 varlen
  fi    : FlashInfer fp8 paged (what vLLM serves today)      -> baseline
  fa2   : FA2 paged over a bf16 copy of the cache (bf16-KV)

Criterion (fixed before measuring, see REPORT.md):
  tri, new : v2 criterion. sanity rel_l2<1e-2, mean_rel<1e-2, min_cos>0.9999;
             vs fi: rel_l2<=1.25*fi+1e-4, mean|d|<=1.25*fi+1e-5,
             max|d|<=fi+2ulp_bf16(max|ref|), min_cos>=fi-1e-5.
  tri8     : looser, justified by Q rounding to e4m3 (rel 2^-4 per element):
             rel_l2<=max(4*fi, 2e-2), mean_rel<3e-2, min_cos>0.999.
             If it fails, it is reported as REJECTED (FP8-QK not acceptable)
             and counts as failure only with STRICT_FP8QK=1.
"""

import json
import math
import os
import time

import torch

from vllm.v1.attention.backends.flashinfer import (
    sm89_fp8kv_dequant_ragged,
    sm89_fp8kv_paged_prefill,
)
from vllm.vllm_flash_attn import flash_attn_varlen_func

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEV = "cuda"
HQ = int(os.environ.get("NUM_Q_HEADS", 16))
HKV = int(os.environ.get("NUM_KV_HEADS", 4))
D = int(os.environ.get("HEAD_DIM", 256))
DTYPE = torch.bfloat16
FP8 = torch.float8_e4m3fn
K_SCALE, V_SCALE = 0.37, 0.81

# ---- criterion (fixed a priori) -------------------------------------------
SANITY_REL_L2 = 1e-2
SANITY_MEAN_REL = 1e-2
SANITY_MIN_COS = 0.9999
REL_FACTOR = 1.25
REL_L2_ABS = 1e-4
MEAN_ABS_ABS = 1e-5
MAX_ULPS = 2
COS_SLACK = 1e-5


def ulp_bf16(x: float) -> float:
    if x == 0:
        return 2.0**-133
    return 2.0 ** (math.floor(math.log2(abs(x))) - 7)


def make_cache(num_pages, page_size, physical, seed=0):
    """Logical [B, H, N, 2D] fp8 cache backed by an NHD or HND buffer."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    if physical == "NHD":
        raw = torch.randn(num_pages, page_size, HKV, 2 * D, device=DEV, generator=g)
        return (raw * 2).to(FP8).permute(0, 2, 1, 3)
    raw = torch.randn(num_pages, HKV, page_size, 2 * D, device=DEV, generator=g)
    return (raw * 2).to(FP8)


def build_block_table(seq_lens, page_size, num_pages, seed=1):
    g = torch.Generator().manual_seed(seed)
    max_pages = max(math.ceil(s / page_size) for s in seq_lens)
    perm = torch.randperm(num_pages - 1, generator=g) + 1  # page 0 = null block
    bt = torch.zeros(len(seq_lens), max_pages + 3, dtype=torch.int32)  # padded
    off = 0
    for i, s in enumerate(seq_lens):
        n = math.ceil(s / page_size)
        bt[i, :n] = perm[off : off + n].to(torch.int32)
        off += n
    assert off <= num_pages - 1
    return bt.to(DEV)


def reference(q, kv, bt, ctx_lens, q_lens, page_size):
    """fp32 attention, causal mask aligned bottom-right (query i of a request
    is at absolute position ctx + i). Output stays fp32."""
    outs, q_off, scale = [], 0, D**-0.5
    for i, (c, ql) in enumerate(zip(ctx_lens, q_lens)):
        s = c + ql
        n = math.ceil(s / page_size)
        pk = kv[bt[i, :n].long()].permute(0, 2, 1, 3).reshape(n * page_size, HKV, 2 * D)[:s]
        k = (pk[..., :D].float() * K_SCALE).repeat_interleave(HQ // HKV, dim=1)
        v = (pk[..., D:].float() * V_SCALE).repeat_interleave(HQ // HKV, dim=1)
        qi = q[q_off : q_off + ql].float()
        o = torch.empty(ql, HQ, D, device=DEV)
        for r0 in range(0, ql, 256):
            r1 = min(ql, r0 + 256)
            sc = torch.einsum("qhd,khd->hqk", qi[r0:r1], k) * scale
            pos = torch.arange(c + r0, c + r1, device=DEV)[:, None]
            mask = torch.arange(s, device=DEV)[None, :] <= pos
            sc = sc.masked_fill(~mask[None], float("-inf"))
            o[r0:r1] = torch.einsum("hqk,khd->qhd", sc.softmax(-1), v)
            del sc
        outs.append(o)
        q_off += ql
        del k, v
    return torch.cat(outs)


def _cu(lens):
    t = torch.zeros(len(lens) + 1, dtype=torch.int32, device=DEV)
    t[1:] = torch.cumsum(torch.tensor(lens, dtype=torch.int32, device=DEV), 0)
    return t


def new_path(q, kv, bt, seq_lens, q_lens, ks, vs):
    """Mirror of FlashInferImpl.forward's patched branch."""
    page_size = kv.shape[2]
    seq_t = torch.tensor(seq_lens, dtype=torch.int32, device=DEV)
    cu_k, cu_q = _cu(seq_lens), _cu(q_lens)
    bt_used = bt[:, : math.ceil(max(seq_lens) / page_size)]
    out = torch.empty_like(q)

    def run():
        k, v = sm89_fp8kv_dequant_ragged(
            kv, bt_used, seq_t, cu_k, sum(seq_lens), ks, vs, D, DTYPE,
            apply_k_scale=False,
        )
        flash_attn_varlen_func(
            q=q, k=k, v=v, max_seqlen_q=max(q_lens), cu_seqlens_q=cu_q,
            max_seqlen_k=max(seq_lens), cu_seqlens_k=cu_k,
            softmax_scale=D**-0.5 * K_SCALE, causal=True, out=out, fa_version=2,
        )
        return out

    return run


def tri_path(q, kv, bt, seq_lens, q_lens, ks, vs, qk_fp8, cfg=None):
    page_size = kv.shape[2]
    seq_t = torch.tensor(seq_lens, dtype=torch.int32, device=DEV)
    cu_q = _cu(q_lens)
    bt_used = bt[:, : math.ceil(max(seq_lens) / page_size)]
    out = torch.empty_like(q)
    return lambda: sm89_fp8kv_paged_prefill(
        q, kv, bt_used, seq_t, cu_q, max(q_lens), ks, vs, D**-0.5, out,
        qk_fp8=qk_fp8, cfg=cfg)


# (block_t, warps, stages, dv_split, block_dk, block_n); BLOCK_M = block_t*G.
# Covers (a) dv_split 2, (b) BLOCK_M 16/32/64 with 4/8 warps, (c) Q re-read per
# D chunk (block_dk 64/128; 256 = whole Q in registers as the old kernel),
# (d) stages 1-3. (e) "no GQA packing" = block_t*G rows of distinct tokens is
# not expressible here; block_t=4 (1 token-row group per head) is its proxy.
SWEEP_CFGS = [
    (16, 4, 2, 1, 256, 64),  # old kernel shape (reference, spills)
    (16, 8, 2, 1, 64, 64), (16, 8, 1, 1, 64, 64), (16, 8, 3, 1, 64, 64),
    (16, 8, 2, 1, 128, 64), (16, 8, 2, 1, 64, 32),
    (16, 4, 2, 2, 64, 64), (16, 8, 2, 2, 64, 64), (16, 4, 1, 2, 64, 64),
    (8, 4, 2, 1, 64, 64), (8, 4, 3, 1, 64, 64), (8, 4, 2, 2, 64, 64),
    (4, 4, 2, 1, 64, 64), (4, 4, 3, 1, 64, 64),
    (32, 8, 2, 2, 64, 64), (32, 8, 1, 4, 64, 64),
]
SWEEP_ROWS = []  # one dict per (case, cfg, qk_fp8)


def kernel_stats(handle):
    if handle is None:
        return {}
    md = getattr(handle, "metadata", None)
    return {"n_regs": getattr(handle, "n_regs", None),
            "n_spills": getattr(handle, "n_spills", None),
            "shared": getattr(md, "shared", None)}


def fi_path(q, kv, bt, seq_lens, q_lens):
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper

    page_size = kv.shape[2]
    phys = kv.permute(0, 2, 1, 3)
    layout = "NHD" if phys.is_contiguous() else "HND"
    k_cache, v_cache = (phys if layout == "NHD" else kv).split(D, dim=-1)
    ws = torch.empty(256 << 20, dtype=torch.uint8, device=DEV)
    w = BatchPrefillWithPagedKVCacheWrapper(ws, layout)
    n_pages = [math.ceil(s / page_size) for s in seq_lens]
    indptr = torch.tensor([0] + torch.tensor(n_pages).cumsum(0).tolist(), dtype=torch.int32)
    indices = torch.cat([bt[i, :n].cpu() for i, n in enumerate(n_pages)]).to(DEV)
    last = torch.tensor([s - (n - 1) * page_size for s, n in zip(seq_lens, n_pages)],
                        dtype=torch.int32)
    qo = torch.tensor([0] + torch.tensor(q_lens).cumsum(0).tolist(), dtype=torch.int32)
    w.plan(qo, indptr, indices, last, HQ, HKV, D, page_size, causal=True,
           q_data_type=DTYPE, kv_data_type=FP8)
    out = torch.empty_like(q)
    return lambda: w.run(q, (k_cache, v_cache), k_scale=K_SCALE, v_scale=V_SCALE, out=out)


def fa2_bf16_path(q, kv, bt, seq_lens, q_lens):
    if kv.shape[2] % 16:
        return None
    phys = kv.permute(0, 2, 1, 3)
    kb = (phys[..., :D].float() * K_SCALE).to(DTYPE).contiguous()
    vb = (phys[..., D:].float() * V_SCALE).to(DTYPE).contiguous()
    seq_t = torch.tensor(seq_lens, dtype=torch.int32, device=DEV)
    cu_q = _cu(q_lens)
    out = torch.empty_like(q)
    return lambda: flash_attn_varlen_func(
        q=q, k=kb, v=vb, max_seqlen_q=max(q_lens), cu_seqlens_q=cu_q,
        max_seqlen_k=max(seq_lens), seqused_k=seq_t, block_table=bt,
        softmax_scale=D**-0.5, causal=True, out=out, fa_version=2)


def metrics(out, ref, q_lens):
    o = out.float()
    if not torch.isfinite(o).all():
        return {"finite": False}
    d = o - ref
    m = {
        "finite": True,
        "max": d.abs().max().item(),
        "mean": d.abs().mean().item(),
        "rel_l2": (d.norm() / ref.norm()).item(),
    }
    rels, coss, off = [], [], 0
    for ql in q_lens:  # per (request, head)
        a, b = o[off : off + ql], ref[off : off + ql]
        off += ql
        for h in range(HQ):
            x, y = a[:, h].flatten(), b[:, h].flatten()
            rels.append(((x - y).norm() / y.norm().clamp_min(1e-30)).item())
            coss.append(torch.nn.functional.cosine_similarity(x, y, dim=0).item())
    m["mean_rel"] = sum(rels) / len(rels)
    m["min_cos"] = min(coss)
    return m


def fmt(name, m):
    if m is None:
        return f"{name}: n/a"
    if not m["finite"]:
        return f"{name}: NaN/Inf"
    return (f"{name}: max={m['max']:.3e} mean={m['mean']:.3e} rel_l2={m['rel_l2']:.3e}"
            f" mean_rel={m['mean_rel']:.3e} min_cos={m['min_cos']:.7f}")


def judge(new, base, max_ref):
    why = []
    if not new["finite"]:
        return ["non-finite output"]
    if new["rel_l2"] >= SANITY_REL_L2:
        why.append("sanity rel_l2")
    if new["mean_rel"] >= SANITY_MEAN_REL:
        why.append("sanity mean_rel")
    if new["min_cos"] <= SANITY_MIN_COS:
        why.append("sanity min_cos")
    if base is not None and base["finite"]:
        if new["rel_l2"] > REL_FACTOR * base["rel_l2"] + REL_L2_ABS:
            why.append("rel_l2 > baseline")
        if new["mean"] > REL_FACTOR * base["mean"] + MEAN_ABS_ABS:
            why.append("mean|d| > baseline")
        if new["max"] > base["max"] + MAX_ULPS * ulp_bf16(max_ref):
            why.append("max|d| > baseline + 2ulp")
        if new["min_cos"] < base["min_cos"] - COS_SLACK:
            why.append("min_cos < baseline")
    return why


def judge_fp8qk(m, base):
    if not m["finite"]:
        return ["non-finite output"]
    why = []
    lim = max(4 * base["rel_l2"], 2e-2) if base and base["finite"] else 2e-2
    if m["rel_l2"] > lim:
        why.append(f"rel_l2>{lim:.2e}")
    if m["mean_rel"] >= 3e-2:
        why.append("mean_rel")
    if m["min_cos"] <= 0.999:
        why.append("min_cos")
    return why


def timeit(fn, iters=10):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


FP8QK_FAILS = []


def case(name, ctx_lens, q_lens, page_size, physical, seed=0, iters=10, sweep=False):
    seq_lens = [c + ql for c, ql in zip(ctx_lens, q_lens)]
    num_pages = sum(math.ceil(s / page_size) for s in seq_lens) + 8
    kv = make_cache(num_pages, page_size, physical, seed)
    bt = build_block_table(seq_lens, page_size, num_pages, seed + 1)
    q = torch.randn(sum(q_lens), HQ, D, device=DEV, dtype=DTYPE,
                    generator=torch.Generator(device=DEV).manual_seed(seed + 2))
    ks = torch.tensor([K_SCALE], device=DEV)
    vs = torch.tensor([V_SCALE], device=DEV)

    runs = {"new": new_path(q, kv, bt, seq_lens, q_lens, ks, vs)}
    errs = {}
    for nm, mk in (("tri", lambda: tri_path(q, kv, bt, seq_lens, q_lens, ks, vs, False)),
                   ("tri8", lambda: tri_path(q, kv, bt, seq_lens, q_lens, ks, vs, True)),
                   ("fi", lambda: fi_path(q, kv, bt, seq_lens, q_lens)),
                   ("fa2", lambda: fa2_bf16_path(q, kv, bt, seq_lens, q_lens))):
        try:
            f = mk()
            if f is not None:
                runs[nm] = f
        except Exception as e:  # noqa: BLE001
            errs[nm] = f"{type(e).__name__}: {e}"
    outs = {}
    for nm, f in list(runs.items()):
        try:
            outs[nm] = f().clone()
        except Exception as e:  # noqa: BLE001
            errs[nm] = f"{type(e).__name__}: {e}"
            runs.pop(nm)
    ref = reference(q, kv, bt, ctx_lens, q_lens, page_size)
    max_ref = ref.abs().max().item()
    ms = {nm: metrics(o, ref, q_lens) for nm, o in outs.items()}
    del ref
    base_name = "fi" if "fi" in ms and ms["fi"]["finite"] else "fa2"
    base = ms.get(base_name)
    verdict, ok = [], True
    for nm in ("new", "tri"):
        why = ["did not run: " + errs.get(nm, "?")] if nm not in ms else judge(ms[nm], base, max_ref)
        ok &= not why
        verdict.append(f"{nm}:{'OK' if not why else 'FAIL ' + ', '.join(why)}")
    why8 = ["did not run: " + errs.get("tri8", "?")] if "tri8" not in ms else judge_fp8qk(ms["tri8"], base)
    if why8:
        FP8QK_FAILS.append(name)
        if os.environ.get("STRICT_FP8QK") == "1":
            ok = False
    verdict.append(f"tri8:{'OK' if not why8 else 'REJECTED ' + ', '.join(why8)}")
    print(f"[{name}] page={page_size} {physical} ctx={ctx_lens} q={q_lens} "
          f"max|ref|={max_ref:.3f} (ulp={ulp_bf16(max_ref):.4g})  "
          f"{' | '.join(verdict)} (vs {base_name})")
    for nm in ("tri", "tri8", "new", "fi", "fa2"):
        print("    " + (fmt(nm, ms.get(nm)) if nm not in errs else f"{nm}: n/a ({errs[nm]})"))
    print("    time: " + "  ".join(f"{nm}={timeit(f, iters):.2f} ms" for nm, f in runs.items()),
          flush=True)
    if sweep:
        for cfg in SWEEP_CFGS:
            for q8 in (False, True):
                row = {"case": name, "page": page_size, "cfg": list(cfg), "qk_fp8": q8}
                try:
                    f = tri_path(q, kv, bt, seq_lens, q_lens, ks, vs, q8, cfg)
                    o = torch.empty_like(q)
                    _, h = sm89_fp8kv_paged_prefill(
                        q, kv, bt[:, : math.ceil(max(seq_lens) / page_size)],
                        torch.tensor(seq_lens, dtype=torch.int32, device=DEV),
                        _cu(q_lens), max(q_lens), ks, vs, D**-0.5, o,
                        qk_fp8=q8, cfg=cfg, return_handle=True)
                    row.update(kernel_stats(h))
                    # exactness of this cfg vs the case's tri/tri8 metrics:
                    # same math, so it must match the default cfg to ~1 ulp.
                    ref_o = outs.get("tri8" if q8 else "tri")
                    if ref_o is not None:
                        row["max_vs_default"] = (o.float() - ref_o.float()).abs().max().item()
                    row["ms"] = timeit(f, iters)
                except Exception as e:  # noqa: BLE001
                    row["error"] = f"{type(e).__name__}: {str(e)[:120]}"
                SWEEP_ROWS.append(row)
                print("    sweep " + json.dumps(row), flush=True)
    return ok


def pick_best(all_ok):
    """BEST_CFG = bf16-QK cfg with 0 spills on every case, numerically equal to
    the default cfg (which passed the accuracy criterion; max diff <= 2 bf16
    ulp of 8.0), minimal summed time over the 80k+128k cases."""
    tot, bad = {}, set()
    for r in SWEEP_ROWS:
        if r["qk_fp8"]:
            continue
        c = tuple(r["cfg"])
        if ("error" in r or r.get("n_spills") not in (0,)
                or r.get("max_vs_default", 0.0) > 2 * ulp_bf16(8.0)):
            bad.add(c)
            continue
        tot[c] = tot.get(c, 0.0) + r["ms"]
    good = {c: t for c, t in tot.items() if c not in bad}
    print("SWEEP_SUMMARY " + json.dumps(
        sorted([[list(c), round(t, 2)] for c, t in good.items()], key=lambda x: x[1])))
    if not good or not all_ok:
        print("BEST_CFG=none (no spill-free cfg passed, or accuracy failed)")
        return
    best = min(good, key=good.get)
    print("BEST_CFG=" + ",".join(map(str, best)) +
          f"  # export VLLM_SM89_FP8KV_TRITON_CFG={','.join(map(str, best))}")


def main():
    assert torch.cuda.get_device_capability() == (8, 9), "run on an sm_89 GPU"
    cases = [
        # mixed batch: long ctx, q=1 after ctx, ctx=0, odd lengths
        ([4096, 6000, 0, 2500], [512, 1, 1500, 333]),
        # causal-diagonal stress: q much longer than ctx and vice versa,
        # q not multiple of any tile, ctx not page aligned
        ([1, 63, 1087, 1089], [127, 1, 65, 2049]),
        # single requests: ctx=0 (pure prefill) and q=1 with ctx
        ([0], [3000]),
        ([20000], [1]),
        # chunked-prefill step: same prompt, 2nd chunk of 2048 over 2048 ctx
        ([2048], [2048]),
    ]
    ok = True
    for page in (16, 64, 1088):
        for phys in ("NHD", "HND"):
            for ctx, ql in cases:
                ok &= case("correctness", ctx, ql, page, phys)
    if os.environ.get("SKIP_LONG") != "1":
        sweep = os.environ.get("SWEEP") == "1"
        for page in (64, 1088):
            ok &= case("80k", [77520], [2480], page, "NHD", iters=5, sweep=sweep)
        for page in (64, 1088):
            ok &= case("128k", [128 * 1024 - 2480], [2480], page, "NHD", iters=3,
                       sweep=sweep)
    if FP8QK_FAILS:
        print(f"FP8-QK variant REJECTED in {len(FP8QK_FAILS)} case(s): use bf16 QK "
              "(VLLM_SM89_FP8KV_PREFILL_TRITON=1)")
    if SWEEP_ROWS:
        pick_best(ok)
    print("ALL OK" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
