# SPDX-License-Identifier: Apache-2.0
"""Correctness + timing test for the SM89 FP8-KV prefill path (dequant + FA2)
of the patched vllm/v1/attention/backends/flashinfer.py (v2).

Run on an sm_89 GPU with the patched file installed:
    python test_sm89_fp8_prefill.py
    SKIP_80K=1 python test_sm89_fp8_prefill.py   # skip the 80k case

Three paths are compared against the SAME fp32 reference (no bf16 rounding of
the reference, TF32 disabled):
  new   : sm89_fp8kv_dequant_ragged (K unscaled, k_scale folded into the
          softmax scale) + flash_attn_varlen_func fa_version=2   (the patch)
  fi    : FlashInfer BatchPrefillWithPagedKVCacheWrapper on the fp8 cache
          (what vLLM serves today)
  fa2   : FA2 paged over a bf16 copy of the dequantized cache (bf16-KV case)

Criterion (fixed before measuring, see NOTES.md):
  sanity (absolute, new path):  all finite;  rel_l2 < 1e-2;
                                mean_rel (per request,head) < 1e-2;
                                min cos-sim per (request,head) > 0.9999
  comparative (new vs fi):      rel_l2_new   <= 1.25*rel_l2_fi   + 1e-4
                                mean|d|_new  <= 1.25*mean|d|_fi  + 1e-5
                                max|d|_new   <= max|d|_fi + 2*ulp_bf16(max|ref|)
                                min_cos_new  >= min_cos_fi - 1e-5
  If FlashInfer cannot run, the comparative check falls back to fa2 and the
  case is marked "(vs fa2)".
"""

import math
import os
import time

import torch

from vllm.v1.attention.backends.flashinfer import sm89_fp8kv_dequant_ragged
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


def timeit(fn, iters=10):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


def case(name, ctx_lens, q_lens, page_size, physical, seed=0, iters=10):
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
    for nm, mk in (("fi", lambda: fi_path(q, kv, bt, seq_lens, q_lens)),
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
    why = judge(ms["new"], ms.get(base_name), max_ref)
    ok = not why
    print(f"[{name}] page={page_size} {physical} ctx={ctx_lens} q={q_lens} "
          f"max|ref|={max_ref:.3f} (ulp={ulp_bf16(max_ref):.4g})  "
          f"{'OK' if ok else 'FAIL ' + ', '.join(why)} (vs {base_name})")
    for nm in ("new", "fi", "fa2"):
        print("    " + (fmt(nm, ms.get(nm)) if nm not in errs else f"{nm}: n/a ({errs[nm]})"))
    print("    time: " + "  ".join(f"{nm}={timeit(f, iters):.2f} ms" for nm, f in runs.items()),
          flush=True)
    return ok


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
    if os.environ.get("SKIP_80K") != "1":
        for page in (64, 1088):
            ok &= case("80k", [78000], [2000], page, "NHD", iters=5)
    print("ALL OK" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
