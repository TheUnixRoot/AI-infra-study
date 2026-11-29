#!/usr/bin/env python3
"""Fase 3 · N3A-1.5 para Gemma 4: Hadamard + GPTQ ternario (PQ2_0, g128) PTQ puro, sin entrenamiento.

Receta N3A-1.5 (= N3A-2 sin --actorder/--static-groups, ver B3.1 `gptq_ternary.py`):
  1. Rotacion Hadamard por bloques (B=512) con signos compartidos por ancho de entrada, solo en DECODER_LINEAR.
  2. Calibracion mixta (build_calib_gemma4.py): 60 % prosa/codigo + 40 % chat/think/tools con IDs especiales reales.
  3. Modo precision mixta: token_embd, per_layer_token_embd, inp_gate, proj y normas quedan intactos (sin rotar/ternarizar).
  4. Propagacion secuencial capa a capa con dos trayectorias (X_fp = limpia, X_q = cuantizada) y proyeccion asimetrica ridge
     W_tgt = W (H_qq + lam I)^-1 (H_qf + lam I), lam = ridge * mean(diag H).
  5. GPTQ en ORDEN LINEAL por bloques fisicos de 128 columnas; escala por bloque = alpha* in [0.72, 1.20] que minimiza el error
     ponderado por H_jj sobre el bloque ya compensado; proyeccion a {-1,0,+1} y propagacion con la inversa de Cholesky.
  6. Refinado global Gauss-Seidel de escalas fp16 (3 pasadas) con los codigos ternarios fijos.

Interruptores heredados de `gemma4_ref.Gemma4Ref` (todo sale de metadatos GGUF, nada por defecto):
  has_ple (PLE), num_kv_shared_layers > 0 (capas sin attn_k/v reutilizan el KV de la capa 13/14) y k_eq_v (V = K cruda).
  --hessian-device cpu|cuda: donde se acumulan Hessianos y corre GPTQ; el forward va por --device.

Solo implementado el modo de precision mixta (recomendado en Gemma 4). El modo compacto (`--ternarize-embd`) no existe todavia.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO / "b3_1_hadamard_bonsai"))

from apply_hadamard_gemma4 import apply_hadamard_gguf  # noqa: E402
from gemma4_ref import Gemma4Ref  # noqa: E402
from gguf_io import is_gemma4_decoder_linear, kv_as_dict, read_gguf_header, sylvester_hadamard  # noqa: E402
from gptq_ternary import (  # noqa: E402  (B3.1 solvers, reused as-is)
    prepare_hessian_cholesky,
    refine_global_scales_n3a,
    snap_twn_block_torch,
    solve_asymmetric_target,
    transform_x_to_had,
)

ALPHAS = (0.72, 0.78, 0.84, 0.88, 0.92, 0.96, 1.00, 1.05, 1.12, 1.20)


class _Stop(Exception):
    pass


# ----------------------------------------------------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------------------------------------------------
def alpha_star_block(W1: torch.Tensor, h_blk: torch.Tensor) -> torch.Tensor:
    """Per-row fp16 scale d = alpha* * d_twn minimizing sum_j H_jj (w_j - q_j)^2 over one [M, 128] block. Returns [M, 1]."""
    d_twn = torch.max(torch.abs(snap_twn_block_torch(W1)), dim=1).values
    best_d = d_twn.to(torch.float16).to(torch.float32)
    best_err = torch.full_like(best_d, float("inf"))
    h = h_blk.clamp(min=0.0)[None, :]
    for a in ALPHAS:
        d = (d_twn * a).to(torch.float16).to(torch.float32)[:, None]
        inv = torch.where(d > 0.0, 1.0 / d, torch.zeros_like(d))
        q = torch.clamp(torch.round(W1 * inv), -1.0, 1.0) * d
        err = ((W1 - q).pow(2) * h).sum(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_d = torch.where(better, d[:, 0], best_d)
    return best_d[:, None]


def gptq_n3a15(
    W_rot: torch.Tensor,
    H_raw: torch.Tensor,
    n_tokens: int,
    group_size: int = 128,
    damp_pct: float = 0.01,
    row_chunk: int = 8192,
    refine_iters: int = 3,
) -> torch.Tensor:
    """Linear-order block-g128 GPTQ with H-weighted alpha* + global fp16 scale refinement. Returns fp16 [M, K] on CPU."""
    M, K = W_rot.shape
    dev = H_raw.device
    diag_H = torch.diag(H_raw * (2.0 / float(n_tokens))).clamp(min=1e-8)
    Hinv_upper, dead, H_full = prepare_hessian_cholesky(H_raw, n_tokens, damp_pct=damp_pct, keep_h=refine_iters > 0)

    out = torch.empty((M, K), dtype=torch.float16, device="cpu")
    for r0 in range(0, M, row_chunk):
        r1 = min(r0 + row_chunk, M)
        W_orig = W_rot[r0:r1].to(device=dev, dtype=torch.float32).clone()
        W = W_orig.clone()
        if dead.any():
            W[:, dead] = 0.0
        Q_phys = torch.zeros_like(W)
        for i1 in range(0, K, group_size):
            i2 = min(i1 + group_size, K)
            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Hinv1 = Hinv_upper[i1:i2, i1:i2]
            d_blk = alpha_star_block(W1, diag_H[i1:i2])
            inv_d = torch.where(d_blk > 0.0, 1.0 / d_blk, torch.zeros_like(d_blk))
            for j in range(i2 - i1):
                w = W1[:, j]
                q = torch.clamp(torch.round(w * inv_d[:, 0]), -1.0, 1.0) * d_blk[:, 0]
                Q1[:, j] = q
                err = (w - q) / Hinv1[j, j]
                W1[:, j:] -= err[:, None] * Hinv1[j, j:][None, :]
                Err1[:, j] = err
            Q_phys[:, i1:i2] = Q1
            if i2 < K:
                W[:, i2:] -= Err1 @ Hinv_upper[i1:i2, i2:]
        del W
        if refine_iters > 0:
            Q_phys = refine_global_scales_n3a(W_orig, H_full, Q_phys, group_size=group_size, n_iters=refine_iters)
        out[r0:r1] = Q_phys.to(dtype=torch.float16, device="cpu")
        del W_orig, Q_phys
    del Hinv_upper, H_full
    return out


def self_test() -> None:
    torch.manual_seed(0)
    K, M, B = 512, 24, 128
    X = torch.randn(4096, K) * (1.0 + 3.0 * torch.rand(K))
    H = X.T @ X
    W = torch.randn(M, K) * 0.05
    d = lambda Q: (Q.float()[:, :B].abs().amax(1))  # noqa: E731
    Q0 = gptq_n3a15(W, H, X.shape[0], refine_iters=0)
    Q3 = gptq_n3a15(W, H, X.shape[0], refine_iters=3)
    for Q in (Q0, Q3):
        g = Q.float().view(M, K // B, B)
        mags = g.abs().amax(-1, keepdim=True)
        ok = ((g == 0) | (g.abs() == mags)).all()  # every entry is 0 or +-d_group
        assert bool(ok), "output is not ternary per group"
    Hn = H * (2.0 / X.shape[0])
    loss = lambda Q: float(((W - Q.float()) @ Hn * (W - Q.float())).sum())  # noqa: E731
    l0, l3 = loss(Q0), loss(Q3)
    assert l3 <= l0 * (1 + 1e-6), f"refinement increased the H-loss: {l3} > {l0}"
    # alpha* is chosen by LOSS (H-weighted block error), never worse per row than the fp16-rounded TWN scale ...
    W1 = torch.randn(4096, B) * 0.05 * torch.exp(torch.randn(4096, B) * 0.5)
    h = torch.exp(torch.randn(B))
    ds = alpha_star_block(W1, h)
    d_twn = torch.max(torch.abs(snap_twn_block_torch(W1)), dim=1).values
    dt = d_twn.to(torch.float16).to(torch.float32)[:, None]
    err = lambda dd: (((W1 - torch.clamp(torch.round(W1 / dd), -1, 1) * dd).pow(2)) * h).sum(1)  # noqa: E731
    assert bool((err(ds) <= err(dt) * (1 + 1e-6)).all()), "alpha* worse than the TWN scale on some row"
    # ... and the scale is NOT bounded by d_twn: both sides of the [0.72, 1.20] grid must actually be used
    ratio = ds[:, 0] / d_twn
    assert float((ratio > 1.005).float().mean()) > 0.05 and float((ratio < 0.995).float().mean()) > 0.05, (
        "alpha* range is truncated on one side"
    )
    assert float(ratio.max()) <= 1.2 + 1e-2 and float(ratio.min()) >= 0.72 - 1e-2
    # hadamard fold/unfold round trip
    Hh = torch.from_numpy(sylvester_hadamard(B))
    s = torch.where(torch.rand(K) > 0.5, 1.0, -1.0)
    Wr = ((W * s[None, :]).view(-1, B) @ Hh).view_as(W)
    Wb = (Wr.view(-1, B) @ Hh).view_as(W) * s[None, :]
    assert torch.allclose(Wb, W, atol=1e-5)
    print(f"[self-test] OK  (H-loss no-refine={l0:.4f} refine={l3:.4f})")


# ----------------------------------------------------------------------------------------------------------------------
# Output verification (also usable stand-alone via --verify-output)
# ----------------------------------------------------------------------------------------------------------------------
def verify_output(inp: Path, out: Path, seed: int, block_size: int) -> dict:
    """Assert the written GGUF carries the SAME signs the solver used, ternary g128 decoder weights, and untouched rest."""
    hi, ho = read_gguf_header(inp), read_gguf_header(out)
    kvo = kv_as_dict(ho)
    fold = sorted(t["name"] for t in hi["tensors"] if is_gemma4_decoder_linear(t["name"]))
    fold_set = set(fold)
    widths = sorted({int(t["dims"][0]) for t in hi["tensors"] if t["name"] in fold_set})
    rng = np.random.default_rng(seed)
    expected = np.concatenate(
        [rng.choice(np.array([-1, 1], dtype=np.int32), size=w).astype(np.float32) for w in widths]
    ).astype(np.int32)

    def i32_arr(key: str) -> np.ndarray:
        return np.frombuffer(kvo[key][1], dtype="<i4")

    assert np.array_equal(i32_arr("prism.hadamard.sign_values"), expected), "sign vector in GGUF != solver signs"
    assert i32_arr("prism.hadamard.sign_widths").tolist() == widths, "sign_widths mismatch"
    assert int(kvo["prism.hadamard.block_size"]) == block_size
    assert kvo["prism.hadamard.tied_output"] is False or kvo["prism.hadamard.tied_output"] == 0
    names_kv = [b.decode() for b in kvo["prism.hadamard.weight_names"][1]]
    assert names_kv == fold, "prism.hadamard.weight_names != decoder linear set"

    ti = {t["name"]: t for t in hi["tensors"]}
    to = {t["name"]: t for t in ho["tensors"]}
    assert list(ti) == list(to), "tensor list/order changed"
    mm_i = np.memmap(inp, dtype=np.uint8, mode="r")
    mm_o = np.memmap(out, dtype=np.uint8, mode="r")
    zero_frac, n_tern, n_same = [], 0, 0
    for name, t in ti.items():
        o = to[name]
        assert t["dims"] == o["dims"] and int(t["type"]) == int(o["type"]), f"{name}: dims/type changed"
        count = int(np.prod(t["dims"]))
        nbytes = count * {0: 4, 1: 2, 30: 2}[int(t["type"])]
        a = mm_i[hi["data_start"] + int(t["offset"]) : hi["data_start"] + int(t["offset"]) + nbytes]
        b = mm_o[ho["data_start"] + int(o["offset"]) : ho["data_start"] + int(o["offset"]) + nbytes]
        if name in fold_set:
            g = np.frombuffer(b, dtype="<f2").astype(np.float32).reshape(t["dims"][1], t["dims"][0] // 128, 128)
            amax = np.abs(g).max(-1, keepdims=True)
            assert bool(((g == 0) | (np.abs(g) == amax)).all()), f"{name}: not ternary per group of 128"
            assert not np.array_equal(a, b), f"{name}: identical to the source (was not quantized)"
            zero_frac.append(float((g == 0).mean()))
            n_tern += 1
        else:
            for s in range(0, nbytes, 256 * 1024 * 1024):
                assert np.array_equal(a[s : s + 256 * 1024 * 1024], b[s : s + 256 * 1024 * 1024]), f"{name}: modified"
            n_same += 1
    info = {
        "signs_identical": True,
        "n_decoder_ternary": n_tern,
        "n_untouched": n_same,
        "mean_zero_fraction": round(float(np.mean(zero_frac)), 4),
    }
    print(f"[verify] OK {json.dumps(info)}", flush=True)
    return info


# ----------------------------------------------------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    t_start = time.monotonic()
    dev = torch.device(args.device)
    hdev = torch.device(args.hessian_device)
    work = args.work_dir
    (work / "tensors").mkdir(parents=True, exist_ok=True)

    ref_f = Gemma4Ref(args.input, device=args.device)
    ref_q = Gemma4Ref(args.input, device=args.device)
    ref_f.preload_globals()
    ref_q.preload_globals()
    L = ref_f.n_layer
    n_layers = L if args.max_layers is None else min(args.max_layers, L)
    sources = sorted({ref_f.kv_source(i) for i in range(L) if not ref_f.has_kv(i)})
    print(
        f"[cfg] layers={L} (processing {n_layers}) has_ple={ref_f.has_ple} n_kv_shared={ref_f.n_kv_shared} "
        f"kv_sources={sources} k_eq_v={[i for i, f in enumerate(ref_f.k_eq_v) if f]} "
        f"fwd_device={dev} hessian_device={hdev}",
        flush=True,
    )

    N, T = args.calib_chunks, args.ctx
    toks = np.fromfile(args.calib_tokens, dtype=np.int32)
    assert toks.size >= N * T, f"calibration has {toks.size} tokens < {N * T}"
    toks = torch.from_numpy(toks[: N * T].astype(np.int64)).view(N, T)
    n_tokens = N * T
    B = args.batch_seqs
    pos = torch.arange(T, device=dev)

    # Rotation setup: identical signs to apply_hadamard_gemma4 (default_rng(seed), widths sorted, one draw per width).
    hdr = read_gguf_header(args.input)
    fold_names = sorted(t["name"] for t in hdr["tensors"] if is_gemma4_decoder_linear(t["name"]))
    widths = sorted({int(t["dims"][0]) for t in hdr["tensors"] if t["name"] in set(fold_names)})
    rng = np.random.default_rng(args.seed)
    signs = {w: torch.from_numpy(rng.choice(np.array([-1, 1], dtype=np.int32), size=w).astype(np.float32)) for w in widths}
    signs_h = {w: s.to(hdev) for w, s in signs.items()}
    H_had = torch.from_numpy(sylvester_hadamard(args.block_size)).to(hdev)

    def fold(Wt: torch.Tensor, width: int) -> torch.Tensor:
        Ws = Wt.float() * signs_h[width][None, :]
        return (Ws.view(-1, args.block_size) @ H_had).view_as(Ws)

    def unfold(Wr: torch.Tensor, width: int) -> torch.Tensor:
        return (Wr.float().view(-1, args.block_size) @ H_had).view_as(Wr) * signs_h[width][None, :]

    state_p = work / "state.pt"
    replace_rot: dict[str, Path] = {}
    il0 = 0
    if args.resume and state_p.exists():
        st = torch.load(state_p, map_location="cpu")
        Xf, Xq, kv_f, kv_q, il0 = st["Xf"], st["Xq"], st["kv_f"], st["kv_q"], int(st["il_next"])
        replace_rot = {k: Path(v) for k, v in st["replace_rot"].items()}
        print(f"[resume] continuing at layer {il0}", flush=True)
    else:
        Xf = torch.empty((N, T, ref_f.n_embd), dtype=torch.float32)
        for s0 in range(0, N, 16):
            x, _ = ref_f.embed(toks[s0 : s0 + 16].to(dev))
            Xf[s0 : s0 + 16] = x.cpu()
        Xq = Xf.clone()  # mixed-precision mode: token_embd is protected, so both trajectories start identical
        kv_f: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        kv_q: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def batch_kv(store: dict, s0: int, s1: int) -> dict:
        return {s: (k[s0:s1].to(dev, torch.float32), v[s0:s1].to(dev, torch.float32)) for s, (k, v) in store.items()}

    def run_layer(ref: Gemma4Ref, il: int, x: torch.Tensor, ple_il, kvb: dict, stop_at: str | None):
        cap: dict[str, torch.Tensor] = {}
        if not ref.has_kv(il):
            assert ref.kv_source(il) in kvb, f"layer {il} needs KV of donor {ref.kv_source(il)} but it is not in this stream's store"

        def hook(name: str, t: torch.Tensor) -> None:
            if name == stop_at:
                cap["x"] = t
                raise _Stop

        try:
            out = ref.layer(il, x, ple_il, pos, kvb, hook if stop_at else None)
        except _Stop:
            return cap["x"], None
        return None, out

    for il in range(il0, n_layers):
        lt = time.monotonic()
        p = f"blk.{il}."
        lw = ref_f.preload_layer(il)
        ref_q.override.update(lw)

        attn_in = [p + "attn_q.weight"]
        if ref_f.has_kv(il):
            attn_in.append(p + "attn_k.weight")
            if not ref_f.k_eq_v[il]:
                attn_in.append(p + "attn_v.weight")
        groups = [
            (attn_in, p + "attn_q.weight"),
            ([p + "attn_output.weight"], p + "attn_output.weight"),
            ([p + "ffn_gate.weight", p + "ffn_up.weight"], p + "ffn_gate.weight"),
            ([p + "ffn_down.weight"], p + "ffn_down.weight"),
        ]
        for names, stop_at in groups:
            K = int(ref_f.tinfo[names[0]]["dims"][0])
            H_qq = torch.zeros((K, K), dtype=torch.float32, device=hdev)
            H_qf = torch.zeros((K, K), dtype=torch.float32, device=hdev)
            with torch.no_grad():
                for s0 in range(0, N, B):
                    s1 = min(s0 + B, N)
                    _, ple = ref_f.embed(toks[s0:s1].to(dev))
                    ple_il = None if ple is None else ple[:, :, il]
                    cf, _ = run_layer(ref_f, il, Xf[s0:s1].to(dev), ple_il, batch_kv(kv_f, s0, s1), stop_at)
                    cq, _ = run_layer(ref_q, il, Xq[s0:s1].to(dev), ple_il, batch_kv(kv_q, s0, s1), stop_at)
                    cf = cf.reshape(-1, K).to(hdev)
                    cq = cq.reshape(-1, K).to(hdev)
                    H_qq.add_(cq.T @ cq)
                    H_qf.add_(cq.T @ cf)
                    del cf, cq
            M_t = solve_asymmetric_target(H_qq, H_qf, ridge_pct=args.ridge)
            del H_qf
            H_rot = transform_x_to_had(H_qq, signs_h[K], H_had)
            del H_qq
            for name in names:
                W_tgt = lw[name].to(hdev) @ M_t
                Q = gptq_n3a15(
                    fold(W_tgt, K), H_rot, n_tokens, damp_pct=args.damp, row_chunk=args.row_chunk,
                    refine_iters=args.refine_iters,
                )
                out_p = work / "tensors" / (name + ".npy")
                np.save(out_p, Q.numpy())
                replace_rot[name] = out_p
                ref_q.override[name] = unfold(Q.to(hdev), K).to(dev)
                del W_tgt, Q
            del M_t, H_rot
            gc.collect()

        # advance both trajectories through the finished layer (and keep KV of the layers that others will reuse)
        num = den = 0.0
        with torch.no_grad():
            for s0 in range(0, N, B):
                s1 = min(s0 + B, N)
                _, ple = ref_f.embed(toks[s0:s1].to(dev))
                ple_il = None if ple is None else ple[:, :, il]
                kvb_f, kvb_q = batch_kv(kv_f, s0, s1), batch_kv(kv_q, s0, s1)
                _, of = run_layer(ref_f, il, Xf[s0:s1].to(dev), ple_il, kvb_f, None)
                _, oq = run_layer(ref_q, il, Xq[s0:s1].to(dev), ple_il, kvb_q, None)
                if il in sources:
                    for store, kvb in ((kv_f, kvb_f), (kv_q, kvb_q)):
                        k, v = kvb[il]
                        if il not in store:
                            store[il] = (
                                torch.empty((N,) + tuple(k.shape[1:]), dtype=torch.float16),
                                torch.empty((N,) + tuple(v.shape[1:]), dtype=torch.float16),
                            )
                        store[il][0][s0:s1] = k.to(torch.float16).cpu()
                        store[il][1][s0:s1] = v.to(torch.float16).cpu()
                Xf[s0:s1], Xq[s0:s1] = of.cpu(), oq.cpu()
                num += float((of - oq).pow(2).sum())
                den += float(of.pow(2).sum())
        ref_f.drop_layer(il)
        ref_q.drop_layer(il)
        del lw
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        print(f"  layer {il:2d}/{n_layers - 1} done in {time.monotonic() - lt:6.1f}s  rel_err(X_q vs X_fp)={num / den:.4e}", flush=True)
        if il in sources:
            kf, kq = kv_f[il][0].float(), kv_q[il][0].float()
            rel = float((kf - kq).pow(2).sum() / kf.pow(2).sum())
            print(f"    KV donor layer {il}: rel_diff(K_q vs K_fp)={rel:.3e}; sharing layers read the quantized stream (kv_q)", flush=True)

        if args.ckpt_every and (il + 1) % args.ckpt_every == 0 and il + 1 < n_layers:
            torch.save(
                {"Xf": Xf, "Xq": Xq, "kv_f": kv_f, "kv_q": kv_q, "il_next": il + 1,
                 "replace_rot": {k: str(v) for k, v in replace_rot.items()}},
                state_p.with_suffix(".tmp"),
            )
            state_p.with_suffix(".tmp").replace(state_p)

    if args.no_write:
        print(f"[no-write] timing run finished in {time.monotonic() - t_start:.1f}s", flush=True)
        return
    if args.max_layers is None:
        assert set(replace_rot) == set(fold_names), (
            f"quantized {len(replace_rot)} tensors but the GGUF has {len(fold_names)} decoder linears: "
            f"missing={sorted(set(fold_names) - set(replace_rot))[:5]}"
        )
    info = apply_hadamard_gguf(
        input_path=args.input, output_path=args.output, mode="hadamard", block_size=args.block_size,
        seed=args.seed, rotate_embd=False, manifest_out=args.output.with_suffix(".manifest.json"),
        replace_rot=replace_rot,
    )
    if args.max_layers is None:
        info["verify"] = verify_output(args.input, args.output, args.seed, args.block_size)
    info["algo"] = "n3a1.5"
    info["layers_quantized"] = n_layers
    info["quantized_tensors"] = len(replace_rot)
    info["calib_chunks"], info["ctx"], info["ridge"], info["damp"] = N, T, args.ridge, args.damp
    info["hessian_device"], info["total_sec"] = args.hessian_device, round(time.monotonic() - t_start, 1)
    args.output.with_suffix(".manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] N3A-1.5 F16 -> {args.output.name} in {info['total_sec']}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", type=Path)
    ap.add_argument("-o", "--output", type=Path)
    ap.add_argument("--calib-tokens", type=Path, default=SCRIPT_DIR / ".build" / "calib_gemma4_e2b_qat_256c.i32")
    ap.add_argument("--calib-chunks", type=int, default=256)
    ap.add_argument("--ctx", "--seq-len", dest="ctx", type=int, default=512)
    ap.add_argument("--batch-seqs", type=int, default=2)
    ap.add_argument("--block-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--ridge", type=float, default=0.08)
    ap.add_argument("--row-chunk", type=int, default=8192)
    ap.add_argument("--refine-iters", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="forward pass device")
    ap.add_argument("--hessian-device", choices=("cpu", "cuda"), default="cpu", help="Hessians + GPTQ solver device")
    ap.add_argument("--max-layers", type=int, default=None, help="smoke test: only quantize the first N layers")
    ap.add_argument("--work-dir", type=Path, default=SCRIPT_DIR / ".tmp" / "n3a15")
    ap.add_argument("--ckpt-every", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-write", action="store_true", help="timing runs: skip writing the output GGUF")
    ap.add_argument("--ternarize-embd", action="store_true", help="not implemented (compact mode)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--verify-output", type=Path, default=None, help="verify an existing N3A-1.5 GGUF against -i (signs, ternary, untouched)")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0
    if args.verify_output is not None:
        if args.input is None:
            ap.error("--verify-output also needs -i/--input (the original F16)")
        verify_output(args.input.resolve(), args.verify_output.resolve(), args.seed, args.block_size)
        return 0
    if args.ternarize_embd:
        raise NotImplementedError("compact mode (--ternarize-embd) is not implemented; use mixed precision")
    if args.input is None or args.output is None:
        ap.error("-i/--input and -o/--output are required")
    args.input, args.output = args.input.resolve(), args.output.resolve()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
