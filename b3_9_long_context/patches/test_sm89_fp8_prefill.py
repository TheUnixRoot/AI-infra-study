# SPDX-License-Identifier: Apache-2.0
"""Test for the SM89 FP8-KV prefill path (dequant + FA2) of the patched
vllm/v1/attention/backends/flashinfer.py.

Run inside the image (with the patched file overlaid) on an sm_89 GPU:

    python test_sm89_fp8_prefill.py            # correctness + timings
    TIMING_CTX=78000 TIMING_Q=2000 python test_sm89_fp8_prefill.py

It does not need a running vLLM server. Geometry defaults to Qwen3.5-4B full
attention layers (16 query heads, 4 KV heads, head_dim 256); override with
NUM_Q_HEADS / NUM_KV_HEADS / HEAD_DIM if the model config says otherwise.
"""

import math
import os
import time

import torch

from vllm.v1.attention.backends.flashinfer import sm89_fp8kv_dequant_ragged
from vllm.vllm_flash_attn import flash_attn_varlen_func

DEV = "cuda"
HQ = int(os.environ.get("NUM_Q_HEADS", 16))
HKV = int(os.environ.get("NUM_KV_HEADS", 4))
D = int(os.environ.get("HEAD_DIM", 256))
DTYPE = torch.bfloat16
FP8 = torch.float8_e4m3fn
TOL = 2e-2


def make_cache(num_pages, page_size, physical="NHD", seed=0):
    """Return the *logical* [B, H, N, 2D] fp8 cache, as forward() receives it,
    backed by an NHD (LBNHC) or HND (LBHNC) physical buffer."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    if physical == "NHD":
        raw = torch.randn(num_pages, page_size, HKV, 2 * D, device=DEV, generator=g)
        raw = (raw * 2).to(FP8)
        logical = raw.permute(0, 2, 1, 3)  # [B, H, N, 2D], non-contiguous
    else:
        raw = torch.randn(num_pages, HKV, page_size, 2 * D, device=DEV, generator=g)
        raw = (raw * 2).to(FP8)
        logical = raw
    return logical


def build_batch(ctx_lens, q_lens, page_size, num_pages, seed=1):
    g = torch.Generator().manual_seed(seed)
    seq_lens = [c + q for c, q in zip(ctx_lens, q_lens)]
    max_pages = max(math.ceil(s / page_size) for s in seq_lens)
    # Random, non-overlapping physical pages; page 0 is the null block.
    perm = torch.randperm(num_pages - 1, generator=g) + 1
    bt = torch.zeros(len(seq_lens), max_pages + 3, dtype=torch.int32)  # padded cols
    off = 0
    for i, s in enumerate(seq_lens):
        n = math.ceil(s / page_size)
        bt[i, :n] = perm[off : off + n].to(torch.int32)
        off += n
    assert off <= num_pages - 1, "not enough pages"
    return seq_lens, bt.to(DEV)


def reference(q, kv_logical, bt, ctx_lens, q_lens, k_scale, v_scale, page_size):
    """Pure PyTorch: dequantize everything, fp32 attention with the causal mask
    aligned to the end (query i of a request sits at position ctx + i)."""
    outs = []
    q_off = 0
    scale = D**-0.5
    for i, (c, ql) in enumerate(zip(ctx_lens, q_lens)):
        s = c + ql
        n = math.ceil(s / page_size)
        pages = bt[i, :n].long()
        kv = kv_logical[pages]  # [n, H, N, 2D]
        kv = kv.permute(0, 2, 1, 3).reshape(n * page_size, HKV, 2 * D)[:s]
        k = kv[..., :D].float() * k_scale
        v = kv[..., D:].float() * v_scale
        k = k.repeat_interleave(HQ // HKV, dim=1)  # GQA: q head h -> kv h//G
        v = v.repeat_interleave(HQ // HKV, dim=1)
        qi = q[q_off : q_off + ql].float()
        o = torch.empty(ql, HQ, D, device=DEV, dtype=torch.float32)
        for r0 in range(0, ql, 256):
            r1 = min(ql, r0 + 256)
            sc = torch.einsum("qhd,khd->hqk", qi[r0:r1], k) * scale
            pos = torch.arange(c + r0, c + r1, device=DEV)[:, None]
            mask = torch.arange(s, device=DEV)[None, :] <= pos
            sc = sc.masked_fill(~mask[None], float("-inf"))
            o[r0:r1] = torch.einsum("hqk,khd->qhd", sc.softmax(-1), v)
        outs.append(o)
        q_off += ql
    return torch.cat(outs).to(DTYPE)


def new_path(q, kv_logical, bt, seq_lens, q_lens, k_scale_t, v_scale_t):
    """Mirror of what FlashInferImpl.forward does in the patched branch."""
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=DEV)
    cu_k = torch.zeros(len(seq_lens) + 1, dtype=torch.int32, device=DEV)
    cu_k[1:] = torch.cumsum(seq_lens_t, 0)
    cu_q = torch.zeros(len(q_lens) + 1, dtype=torch.int32, device=DEV)
    cu_q[1:] = torch.cumsum(torch.tensor(q_lens, device=DEV, dtype=torch.int32), 0)
    page_size = kv_logical.shape[2]
    max_seq = max(seq_lens)
    bt_used = bt[:, : math.ceil(max_seq / page_size)]
    out = torch.empty_like(q)

    def run():
        k, v = sm89_fp8kv_dequant_ragged(
            kv_logical, bt_used, seq_lens_t, cu_k, sum(seq_lens),
            k_scale_t, v_scale_t, D, DTYPE,
        )
        flash_attn_varlen_func(
            q=q, k=k, v=v, max_seqlen_q=max(q_lens), cu_seqlens_q=cu_q,
            max_seqlen_k=max_seq, cu_seqlens_k=cu_k, softmax_scale=D**-0.5,
            causal=True, out=out, fa_version=2,
        )
        return out

    return run


def flashinfer_fp8_path(q, kv_logical, bt, seq_lens, q_lens, k_scale, v_scale):
    """Original path: FlashInfer native paged prefill reading FP8 (for timing)."""
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper

    page_size = kv_logical.shape[2]
    phys = kv_logical.permute(0, 2, 1, 3)  # NHD view
    layout = "NHD" if phys.is_contiguous() else "HND"
    cache = phys if layout == "NHD" else kv_logical
    k_cache, v_cache = cache.split(D, dim=-1)
    ws = torch.empty(256 << 20, dtype=torch.uint8, device=DEV)
    w = BatchPrefillWithPagedKVCacheWrapper(ws, layout)
    n_pages = [math.ceil(s / page_size) for s in seq_lens]
    indptr = torch.tensor([0] + list(torch.tensor(n_pages).cumsum(0)), dtype=torch.int32)
    indices = torch.cat([bt[i, :n].cpu() for i, n in enumerate(n_pages)]).to(DEV)
    last = torch.tensor([s - (n - 1) * page_size for s, n in zip(seq_lens, n_pages)],
                        dtype=torch.int32)
    qo = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32)
    w.plan(qo, indptr, indices, last, HQ, HKV, D, page_size, causal=True,
           q_data_type=DTYPE, kv_data_type=FP8)
    out = torch.empty_like(q)
    return lambda: w.run(q, (k_cache, v_cache), k_scale=k_scale, v_scale=v_scale, out=out)


def fa2_bf16_path(q, kv_logical, bt, seq_lens, q_lens, k_scale, v_scale):
    """What a bf16-KV deployment runs: FA2 paged over a bf16 cache (timing only)."""
    page_size = kv_logical.shape[2]
    if page_size % 16:
        return None
    phys = kv_logical.permute(0, 2, 1, 3)  # [B, N, H, 2D]
    kb = (phys[..., :D].float() * k_scale).to(DTYPE).contiguous()
    vb = (phys[..., D:].float() * v_scale).to(DTYPE).contiguous()
    seq_t = torch.tensor(seq_lens, dtype=torch.int32, device=DEV)
    cu_q = torch.zeros(len(q_lens) + 1, dtype=torch.int32, device=DEV)
    cu_q[1:] = torch.cumsum(torch.tensor(q_lens, device=DEV, dtype=torch.int32), 0)
    out = torch.empty_like(q)
    return lambda: flash_attn_varlen_func(
        q=q, k=kb, v=vb, max_seqlen_q=max(q_lens), cu_seqlens_q=cu_q,
        max_seqlen_k=max(seq_lens), seqused_k=seq_t, block_table=bt,
        softmax_scale=D**-0.5, causal=True, out=out, fa_version=2)


def timeit(fn, iters=10):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


def case(name, ctx_lens, q_lens, page_size, physical, check=True):
    seq_lens = [c + q for c, q in zip(ctx_lens, q_lens)]
    num_pages = sum(math.ceil(s / page_size) for s in seq_lens) + 8
    kv = make_cache(num_pages, page_size, physical)
    seq_lens, bt = build_batch(ctx_lens, q_lens, page_size, num_pages)
    q = torch.randn(sum(q_lens), HQ, D, device=DEV, dtype=DTYPE)
    k_scale, v_scale = 0.37, 0.81
    ks = torch.tensor([k_scale], device=DEV, dtype=torch.float32)
    vs = torch.tensor([v_scale], device=DEV, dtype=torch.float32)

    run_new = new_path(q, kv, bt, seq_lens, q_lens, ks, vs)
    out = run_new().clone()
    line = f"[{name}] page={page_size} {physical} ctx={ctx_lens} q={q_lens}"
    ok = True
    if check:
        ref = reference(q, kv, bt, ctx_lens, q_lens, k_scale, v_scale, page_size)
        err = (out.float() - ref.float()).abs().max().item()
        ok = err <= TOL and torch.isfinite(out).all().item()
        line += f"  max|d|={err:.3e} {'OK' if ok else 'FAIL'}"
    line += f"\n    new(dequant+FA2)={timeit(run_new):.2f} ms"
    try:
        line += f"  flashinfer_fp8={timeit(flashinfer_fp8_path(q, kv, bt, seq_lens, q_lens, k_scale, v_scale)):.2f} ms"
    except Exception as e:  # timing aid only
        line += f"  flashinfer_fp8=n/a ({type(e).__name__}: {e})"
    try:
        f = fa2_bf16_path(q, kv, bt, seq_lens, q_lens, k_scale, v_scale)
        if f is not None:
            line += f"  fa2_bf16_paged={timeit(f):.2f} ms"
    except Exception as e:
        line += f"  fa2_bf16_paged=n/a ({type(e).__name__}: {e})"
    print(line, flush=True)
    return ok


def main():
    assert torch.cuda.get_device_capability() == (8, 9), "run on an sm_89 GPU"
    ctx = [4096, 6000, 0, 2500]
    ql = [512, 1, 1500, 333]
    ok = True
    for page in (16, 64, 1088):
        for phys in ("NHD", "HND"):
            ok &= case("correctness", ctx, ql, page, phys)
    tc = int(os.environ.get("TIMING_CTX", 78000))
    tq = int(os.environ.get("TIMING_Q", 2000))
    for page in (64, 1088):
        case("timing", [tc], [tq], page, "NHD", check=os.environ.get("CHECK_BIG") == "1")
    print("ALL OK" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
