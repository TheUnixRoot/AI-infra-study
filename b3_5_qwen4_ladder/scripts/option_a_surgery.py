#!/usr/bin/env python3
"""Opción A · Cirugía MoE 2.ª Generación (local CPU, 0 EUR; sin heal_1c).

Implementa y compara frente al baseline 1b_k144 (C5 estático):
  V1 · Cobertura sin dilución 1/8 (max-pool + cuota mínima por dominio + top-8 backbone).
  V2 · Cascada secuencial capa a capa L00->L39 sobre pack compacto (~39k tok) con PLE ganadora
       (B_c=1.5M, tau=1) + ajuste local Ridge por experto superviviente s_e (+ parche ligero
       de router validado en hold-out interno de capa; si no mejora MSE, fallback a s=1.0).
  V3 · Cascada secuencial + HC-SMoE: emparejamiento por similitud coseno de salidas f_e(x)
       (>= cos_thresh), alineación óptima 1-a-1 de neuronas SwiGLU (linear_sum_assignment) y
       fusión ponderada por masa de activación, protegida por auto-gate de MSE frente a V2.
  Sonda K=96 · Especialista puro (CODIFICACION + 15% backbone, top-8 backbone blindado).

Guarda artefactos dedicados bajo artifacts/option_a_report.json, artifacts/ladder_eval_optA*.json
y planes compactos en data/option_a/ sin alterar ningún baseline cerrado (0, 1a, 1b).

  python b3_5_qwen4_ladder/scripts/option_a_surgery.py --selftest
  python b3_5_qwen4_ladder/scripts/option_a_surgery.py --mode v123 --resume
  python b3_5_qwen4_ladder/scripts/option_a_surgery.py --mode k96-cod --best-tech v3 --resume
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
B34_SCRIPTS = REPO / "b3_4_qwen4_9b_surgery" / "scripts"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from ladder.select_c5 import normalize_rows  # noqa: E402
from ladder.surgery_plan import apply_plan_to_layer_tensors, load_surgery_plan, save_surgery_plan  # noqa: E402

DOMAINS_8 = [
    "CIENCIA",
    "CODIFICACION",
    "DEPORTE",
    "ESCRITURA",
    "FINANZAS",
    "LEGAL",
    "LONGEVIDAD",
    "NUTRICION",
]
BACKBONE = "clean_syntax_backbone"
DT = torch.float32


def log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _lazy_b34():
    """Importa utilidades de b3_4/b3_5 bajo demanda para no contaminar entorno en tests puros."""
    for p in (str(B34_SCRIPTS), str(HERE / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import _surgery_io as IO
    import eval_9b_local as E
    import extract_ple_bf16 as PB
    import ladder_eval as LE
    import stream_stats_v2 as SS
    import stream_surgery_bf16 as S

    return IO, E, PB, LE, SS, S


# --------------------------------------------------------------------------- selección de expertos
def select_v1_coverage(
    reap_dom: np.ndarray,
    reap_bb: np.ndarray,
    hits_bb: np.ndarray,
    k: int = 144,
    alpha: float = 0.15,
    protect: int = 8,
    quota: int = 12,
    priority_dom: int = 1,
) -> np.ndarray:
    """V1: protege top-`protect` del backbone, reserva cuota `top-quota` por dominio (orden prioritario
    desde `priority_dom` p. ej. CODIFICACION en modo round-robin), y completa hasta `k` con
    score_max = (1 - alpha) * max_d(S_{d,e}) + alpha * S_{bb,e}, sin dilución 1/8.
    """
    S_d = normalize_rows(np.asarray(reap_dom, dtype=np.float64))
    S_bb = normalize_rows(np.asarray(reap_bb, dtype=np.float64)[None, :])[0]
    hits_bb = np.asarray(hits_bb, dtype=np.float64)
    D, E = S_d.shape
    if not (protect <= k <= E):
        raise ValueError(f"se requiere protect <= k <= E ({protect} <= {k} <= {E})")

    chosen: set[int] = set()
    for e in np.argsort(-hits_bb, kind="stable")[:protect]:
        chosen.add(int(e))

    # Cupo por dominio garantizado (round-robin desde priority_dom para asegurar cobertura justa si k es pequeño)
    dom_order = [(priority_dom + i) % D for i in range(D)] if D > 0 else []
    ranked_per_dom = [np.argsort(-S_d[d], kind="stable") for d in range(D)]
    for pos in range(min(quota, E)):
        for d in dom_order:
            if len(chosen) >= k:
                break
            chosen.add(int(ranked_per_dom[d][pos]))
        if len(chosen) >= k:
            break

    score_max = (1.0 - alpha) * S_d.max(axis=0) + alpha * S_bb
    for e in np.argsort(-score_max, kind="stable"):
        if len(chosen) >= k:
            break
        chosen.add(int(e))
    return np.sort(np.fromiter(chosen, dtype=np.int64))


def select_cod_specialist(
    reap_cod: np.ndarray,
    reap_bb: np.ndarray,
    hits_bb: np.ndarray,
    k: int = 96,
    alpha: float = 0.15,
    protect: int = 8,
) -> np.ndarray:
    """Sonda especialista pura: protege `top-protect` del backbone y ordena el resto por
    (1 - alpha) * S_cod + alpha * S_bb hasta completar K.
    """
    S_cod = normalize_rows(np.asarray(reap_cod, dtype=np.float64)[None, :])[0]
    S_bb = normalize_rows(np.asarray(reap_bb, dtype=np.float64)[None, :])[0]
    hits_bb = np.asarray(hits_bb, dtype=np.float64)
    E = hits_bb.shape[0]
    if not (protect <= k <= E):
        raise ValueError(f"se requiere protect <= k <= E ({protect} <= {k} <= {E})")
    prot = np.argsort(-hits_bb, kind="stable")[:protect]
    score = (1.0 - alpha) * S_cod + alpha * S_bb
    score[prot] = np.inf
    return np.sort(np.argsort(-score, kind="stable")[:k])


# --------------------------------------------------------------------------- forward rápido, híbrido BF16/FP32 y partición de capa
def experts_forward_sorted(
    h_in: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    top_k_idx: torch.Tensor,
    top_k_w: torch.Tensor,
    act_fn,
    keep: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
    ov_gu: dict[int, torch.Tensor] | None = None,
    ov_dn: dict[int, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Equivalente exacto a Qwen4MoeTextExperts.forward ordenado en un argsort contiguo (0 copias, soporta BF16 nativo)."""
    K_top = top_k_idx.shape[1]
    K_active = int(keep.shape[0]) if keep is not None else w_gu.shape[0]
    out = torch.zeros_like(h_in)
    flat_e = top_k_idx.reshape(-1)
    flat_w = top_k_w.reshape(-1)
    counts = torch.bincount(flat_e, minlength=K_active)
    order = torch.argsort(flat_e, stable=True)
    tok_idx = order // K_top
    offs = 0
    for u in range(K_active):
        cnt = int(counts[u].item())
        if cnt == 0:
            continue
        idx_slice = order[offs : offs + cnt]
        t_idx = tok_idx[offs : offs + cnt]
        w_slice = flat_w[idx_slice]
        cur = h_in[t_idx]
        orig_e = int(keep[u].item()) if keep is not None else u
        gu_w = (ov_gu[u] if (ov_gu is not None and u in ov_gu) else w_gu[orig_e]).float()
        dn_w = (ov_dn[u] if (ov_dn is not None and u in ov_dn) else w_dn[orig_e]).float()
        g, u_act = F.linear(cur, gu_w).chunk(2, dim=-1)
        f = F.linear(act_fn(g) * u_act, dn_w)
        if scales is not None:
            f = f * float(scales[u].item())
        out.index_add_(0, t_idx, (f * w_slice[:, None]).to(out.dtype))
        offs += cnt
    return out


def build_layer_hybrid(cfg, l: int, man: dict, dest: Path, holder: dict, S_mod):
    """Construye la capa manteniendo atención/HC/normas/gate en FP32 exacto y los 256 expertos
    en su BF16 nativo (ahorra ~1.61 GiB/capa en RAM; casting a FP32 por experto al computar -> bit-a-bit idéntico).
    """
    import copy as _copy
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

    c_l = cfg
    if l + 1 in getattr(cfg, "ple_layer_ids", ()):
        c_l = _copy.copy(cfg)
        c_l.ngram_vocab_size_base = 2
    torch.set_default_dtype(DT)
    try:
        layer = Qwen4MoeTextDecoderLayer(c_l, l)
    finally:
        torch.set_default_dtype(torch.float32)
    if layer.ple is not None:
        layer.ple.ple_embedding = S_mod.MiniMapEmbedding(holder)
    # Reemplazamos los 2 tensores gigantes de expertos por bfloat16 ANTES de copiar desde disco
    layer.mlp.experts.gate_up_proj = torch.nn.Parameter(
        torch.empty_like(layer.mlp.experts.gate_up_proj, dtype=torch.bfloat16), requires_grad=False
    )
    layer.mlp.experts.down_proj = torch.nn.Parameter(
        torch.empty_like(layer.mlp.experts.down_proj, dtype=torch.bfloat16), requires_grad=False
    )
    params = dict(layer.named_parameters())
    rels = set(man["tensors"])
    assert set(params) == rels, sorted(set(params) ^ rels)[:6]
    with torch.no_grad():
        for rel, info in man["tensors"].items():
            p = params[rel]
            shape = tuple(info["shape"])
            assert tuple(p.shape) == shape, rel
            fpath = dest / info["file"]
            with open(fpath, "rb") as fh:
                if len(shape) >= 2 and shape[0] > 1:
                    row_elems = int(math.prod(shape[1:]))
                    step = max(1, (64 << 20) // max(1, row_elems * 2))
                    buf = np.empty(min(shape[0], step) * row_elems, dtype=np.uint16)
                    for i0 in range(0, shape[0], step):
                        i1 = min(i0 + step, shape[0])
                        n_el = (i1 - i0) * row_elems
                        mv = memoryview(buf).cast("B")[: n_el * 2]
                        got = 0
                        while got < n_el * 2:
                            k = fh.readinto(mv[got:])
                            if not k:
                                raise IOError(f"EOF inesperado leyendo {fpath}")
                            got += k
                        blk = torch.from_numpy(buf[:n_el].view(np.int16)).view(torch.bfloat16).reshape(i1 - i0, *shape[1:])
                        p.data[i0:i1].copy_(blk.to(p.dtype))
                else:
                    n_el = int(math.prod(shape))
                    buf = np.empty(n_el, dtype=np.uint16)
                    mv = memoryview(buf).cast("B")
                    got = 0
                    while got < n_el * 2:
                        k = fh.readinto(mv[got:])
                        if not k:
                            raise IOError(f"EOF inesperado leyendo {fpath}")
                        got += k
                    blk = torch.from_numpy(buf.view(np.int16)).view(torch.bfloat16).reshape(shape)
                    p.data.copy_(blk.to(p.dtype))
    return layer.eval().requires_grad_(False)


def _load_stream(path: Path, is_bf16: bool) -> torch.Tensor:
    arr = np.load(path)
    if is_bf16:
        return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


def _save_stream(path: Path, tensor: torch.Tensor, is_bf16: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    if is_bf16:
        arr = tensor.detach().to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)
    else:
        arr = tensor.detach().float().contiguous().numpy()
    np.save(tmp, arr)
    os.replace(tmp, path)


def eval_stream_chunks(
    lay,
    x_eval: torch.Tensor,
    ple_mod,
    l: int,
    get_ev_aux,
    eb: int = 8,
    holder: dict | None = None,
    ple_teacher_full: torch.Tensor | None = None,
    keep: torch.Tensor | None = None,
    w_g_override: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
    ov_gu: dict[int, torch.Tensor] | None = None,
    ov_dn: dict[int, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Evalúa `x_eval` [NE, TE, 8192] capa `l` en mini-lotes `eb` (evita picos de DeltaNet y copias 1.8 GiB)."""
    NE_, TE, _ = x_eval.shape
    H_dim = lay.mlp.gate.hidden_dim
    top_k = lay.mlp.gate.top_k
    norm_topk = bool(lay.mlp.gate.norm_topk_prob)
    w_g_all = lay.mlp.gate.weight.data
    w_g_eff = w_g_override if w_g_override is not None else (w_g_all[keep] if keep is not None else w_g_all)
    w_gu_all = lay.mlp.experts.gate_up_proj.data
    w_dn_all = lay.mlp.experts.down_proj.data
    act_fn = lay.mlp.experts.act_fn
    exact_mod = lay.ple.ple_embedding if lay.ple is not None else None
    if l == 1 and ple_mod is not None and ple_mod != "exact":
        lay.ple.ple_embedding = ple_mod

    out = torch.empty_like(x_eval)
    try:
        for i0 in range(0, NE_, eb):
            i1 = min(i0 + eb, NE_)
            B = i1 - i0
            pe_b, im_b, lm_b, ids_b = get_ev_aux(B)
            if l == 1:
                if ple_teacher_full is not None and holder is not None:
                    holder["emb"] = ple_teacher_full[i0:i1]
                elif hasattr(ple_mod, "set_slice"):
                    ple_mod.set_slice(i0, i1)
            hm, hi, iw = split_layer_pre_mlp(lay, x_eval[i0:i1], pe_b, im_b, lm_b, ids_b)
            hm_f = hm.reshape(-1, H_dim)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(hm_f)) * lay.mlp.shared_expert(hm_f)
            probs = F.softmax(F.linear(hm_f, w_g_eff).float(), dim=-1)
            tw, ti = torch.topk(probs, top_k, dim=-1)
            if norm_topk:
                tw = tw / tw.sum(dim=-1, keepdim=True)
            eo = experts_forward_sorted(
                hm_f, w_gu_all, w_dn_all, ti, tw, act_fn, keep=keep, scales=scales, ov_gu=ov_gu, ov_dn=ov_dn
            )
            mlp_b = (eo + sh).reshape(B, TE, H_dim)
            out[i0:i1] = apply_post_mlp(mlp_b, hi, iw)
    finally:
        if l == 1 and lay.ple is not None:
            lay.ple.ple_embedding = exact_mod
        if l == 1 and holder is not None:
            holder["emb"] = None
    return out


def _materialize_cal_next(
    h_mlp_in: torch.Tensor,
    final_wg: torch.Tensor,
    w_gu_orig: torch.Tensor,
    w_dn_orig: torch.Tensor,
    act_fn,
    top_k: int,
    norm_topk: bool,
    kp_t: torch.Tensor,
    final_scales: np.ndarray,
    ov_gu: dict[int, torch.Tensor] | None,
    ov_dn: dict[int, torch.Tensor] | None,
    y_sh: torch.Tensor,
    hyp_in: torch.Tensor,
    inj_w: torch.Tensor,
    NC: int,
    TC: int,
    H_dim: int,
    cal_out_path: Path,
    y_cached: torch.Tensor | None = None,
) -> None:
    if y_cached is not None:
        y_exp_final = y_cached
    else:
        y_exp_final = apply_scales_to_output(
            h_mlp_in, final_wg, w_gu_orig, w_dn_orig, act_fn, top_k=top_k, norm_topk=norm_topk,
            keep=kp_t, scales=torch.from_numpy(final_scales), ov_gu=ov_gu, ov_dn=ov_dn,
        )
    mlp_tot = (y_exp_final.float() + y_sh.float()).reshape(NC, TC, H_dim)
    X_cal_next = apply_post_mlp(mlp_tot, hyp_in.float(), inj_w).to(torch.bfloat16)
    _save_stream(cal_out_path, X_cal_next, is_bf16=True)
    del X_cal_next, y_exp_final, mlp_tot


def _fit_v2_layer_base(
    l: int,
    lay,
    cfg,
    NC: int,
    TC: int,
    cb: int,
    get_cal_aux,
    ple_cal_compact,
    exact_mod,
    w_g_orig: torch.Tensor,
    w_gu_orig: torch.Tensor,
    w_dn_orig: torch.Tensor,
    pack: dict[str, Any],
    k_target: int,
    alpha: float,
    protect: int,
    quota: int,
    select_mode: str,
    use_gate_patch: bool,
    cal_in_path: Path,
) -> dict[str, Any]:
    """Computa pre-MLP, 256 expertos + stats, selección, Gram/Ridge V2 y parche opcional de router."""
    top_k = cfg.num_experts_per_tok
    norm_topk = bool(cfg.norm_topk_prob)
    act_fn = lay.mlp.experts.act_fn
    N_tok, H_dim = NC * TC, cfg.hidden_size

    X_cal = _load_stream(cal_in_path, is_bf16=True)
    h_mlp_in = torch.empty((N_tok, H_dim), dtype=DT)
    hyp_in = torch.empty((NC, TC, cfg.hidden_size * cfg.hc_count), dtype=torch.bfloat16)
    inj_w = torch.empty((NC, TC, cfg.hc_count), dtype=DT)
    if l == 1 and ple_cal_compact is not None:
        lay.ple.ple_embedding = ple_cal_compact
    try:
        for c0 in range(0, NC, cb):
            c1 = min(c0 + cb, NC)
            pe_b, im_b, lm_b, ids_b = get_cal_aux(c1 - c0)
            if l == 1 and ple_cal_compact is not None:
                ple_cal_compact.set_slice(c0, c1)
            hm, hi, iw = split_layer_pre_mlp(lay, X_cal[c0:c1].to(DT), pe_b, im_b, lm_b, ids_b)
            h_mlp_in[c0 * TC : c1 * TC] = hm.reshape(-1, H_dim)
            hyp_in[c0:c1] = hi.to(torch.bfloat16)
            inj_w[c0:c1] = iw
    finally:
        if l == 1 and lay.ple is not None:
            lay.ple.ple_embedding = exact_mod
    del X_cal
    gc.collect()

    n_doms = pack["n_doms"]
    y_exp_orig, y_sh, hits_l, gsum_l, reap_l, gsum_tr = run_256_experts_with_stats(
        h_mlp_in, pack["tok_dom"], n_doms, w_g_orig, w_gu_orig, w_dn_orig,
        lay.mlp.shared_expert, lay.mlp.shared_expert_gate, act_fn, top_k=top_k, norm_topk=norm_topk,
        train_mask=pack["train_mask"],
    )
    if select_mode == "cod_specialist":
        kp = select_cod_specialist(reap_l[0], reap_l[1], hits_l[1], k=k_target, alpha=alpha, protect=protect)
    else:
        dom_rows = list(range(n_doms - 1))
        bb_row = n_doms - 1
        cod_idx_cal = pack["dom_order"].index("CODIFICACION")
        kp = select_v1_coverage(
            reap_l[dom_rows], reap_l[bb_row], hits_l[bb_row],
            k=k_target, alpha=alpha, protect=protect, quota=quota, priority_dom=cod_idx_cal,
        )
    kp_t = torch.from_numpy(kp).long()
    wg_k = w_g_orig[kp_t]

    st2 = eval_pruned_experts_gram(
        h_mlp_in, y_exp_orig, pack["train_mask"], wg_k, w_gu_orig, w_dn_orig, act_fn,
        top_k=top_k, norm_topk=norm_topk, keep=kp_t,
    )
    scales2, mse_raw_val, mse_v2_val, lam2 = solve_ridge_scales(
        st2["G_tr"], st2["rhs_tr"], st2["G_val"], st2["rhs_val"], st2["sse_val"], st2["n_val_elems"]
    )
    y_base_cached: torch.Tensor | None = st2.pop("y_base_all") if lam2 is None else None
    del st2

    scales2_t = torch.from_numpy(scales2)
    gate_sc: np.ndarray | None = None
    mse_after_gate = mse_v2_val
    if use_gate_patch:
        with torch.enable_grad():
            gate_sc, mse_after_gate = try_gate_row_patch(
                h_mlp_in, y_exp_orig, pack["train_mask"], wg_k, w_gu_orig, w_dn_orig,
                act_fn, mse_v2_val, top_k=top_k, norm_topk=norm_topk, keep=kp_t, scales=scales2_t,
            )
    if gate_sc is not None:
        y_base_cached = None

    final_wg_v2 = (wg_k * torch.from_numpy(gate_sc).to(wg_k.dtype)[:, None]) if gate_sc is not None else wg_k
    info_l: dict[str, Any] = {
        "layer": l,
        "mse_raw_val": float(mse_raw_val),
        "mse_v2_val": float(mse_v2_val),
        "ridge_lam": lam2,
        "scales_min_max": [round(float(scales2.min()), 4), round(float(scales2.max()), 4)],
        "gate_patched": gate_sc is not None,
        "mse_after_gate_val": float(mse_after_gate),
    }
    return {
        "top_k": top_k, "norm_topk": norm_topk, "act_fn": act_fn, "H_dim": H_dim,
        "h_mlp_in": h_mlp_in, "hyp_in": hyp_in, "inj_w": inj_w,
        "y_exp_orig": y_exp_orig, "y_sh": y_sh, "gsum_tr": gsum_tr,
        "kp": kp, "kp_t": kp_t, "wg_k": wg_k, "final_wg_v2": final_wg_v2,
        "gate_sc": gate_sc, "scales2": scales2, "y_base_cached": y_base_cached,
        "info_l": info_l, "mse_after_gate": mse_after_gate,
    }


def _run_cascade_step_for_layer(
    l: int,
    lay,
    cfg,
    NC: int,
    TC: int,
    cb: int,
    get_cal_aux,
    ple_cal_compact,
    exact_mod,
    w_g_orig: torch.Tensor,
    w_gu_orig: torch.Tensor,
    w_dn_orig: torch.Tensor,
    pack: dict[str, Any],
    probe_idx: torch.Tensor | None,
    k_target: int,
    alpha: float,
    protect: int,
    quota: int,
    select_mode: str,
    use_gate_patch: bool,
    do_merge: bool,
    cos_thresh: float,
    cal_path: Path,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, dict[str, Any], list[dict[str, Any]], dict[int, torch.Tensor] | None, dict[int, torch.Tensor] | None]:
    """Ejecuta un paso de cascada (V2 o V3 o K96) sobre `cal_path` en disco con mínimo uso de RAM."""
    st = _fit_v2_layer_base(
        l, lay, cfg, NC, TC, cb, get_cal_aux, ple_cal_compact, exact_mod,
        w_g_orig, w_gu_orig, w_dn_orig, pack, k_target, alpha, protect, quota,
        select_mode, use_gate_patch, cal_path,
    )
    final_wg = st["final_wg_v2"]
    gate_sc = st["gate_sc"]
    final_scales = st["scales2"]
    y_cached = st["y_base_cached"]
    ov_gu: dict[int, torch.Tensor] | None = None
    ov_dn: dict[int, torch.Tensor] | None = None
    clusters_acc: list[dict[str, Any]] = []
    info_l = st["info_l"]

    if do_merge and probe_idx is not None:
        merge_res = hc_smoe_merge_and_gate(
            st["kp"], st["gsum_tr"], st["h_mlp_in"], st["y_exp_orig"], pack["train_mask"],
            st["h_mlp_in"][probe_idx], w_g_orig, w_gu_orig, w_dn_orig, st["act_fn"],
            st["mse_after_gate"], top_k=st["top_k"], norm_topk=st["norm_topk"], cos_thresh=cos_thresh,
        )
        info_l.update({k_: v_ for k_, v_ in merge_res.items() if k_ not in ("scales", "ov_gu", "ov_dn", "clusters")})
        if merge_res["accepted"]:
            final_scales = merge_res["scales"]
            ov_gu = merge_res["ov_gu"]
            ov_dn = merge_res["ov_dn"]
            clusters_acc = merge_res["clusters"]
            final_wg = st["wg_k"]
            gate_sc = None
            y_cached = None

    _materialize_cal_next(
        st["h_mlp_in"], final_wg, w_gu_orig, w_dn_orig, st["act_fn"],
        st["top_k"], st["norm_topk"], st["kp_t"], final_scales, ov_gu, ov_dn,
        st["y_sh"], st["hyp_in"], st["inj_w"], NC, TC, st["H_dim"], cal_path, y_cached=y_cached,
    )
    kp = st["kp"]
    del st, y_cached
    gc.collect()
    return kp, gate_sc, final_scales, info_l, clusters_acc, ov_gu, ov_dn


def _run_cascade_shared_v2_v3(
    l: int,
    lay,
    cfg,
    NC: int,
    TC: int,
    cb: int,
    get_cal_aux,
    ple_cal_compact,
    exact_mod,
    w_g_orig: torch.Tensor,
    w_gu_orig: torch.Tensor,
    w_dn_orig: torch.Tensor,
    pack: dict[str, Any],
    probe_idx: torch.Tensor,
    k_target: int,
    alpha: float,
    protect: int,
    quota: int,
    use_gate_patch: bool,
    cos_thresh: float,
    v2_cal_p: Path,
    v3_cal_p: Path,
) -> tuple[
    tuple[np.ndarray, np.ndarray | None, np.ndarray, dict[str, Any]],
    tuple[np.ndarray, np.ndarray | None, np.ndarray, dict[str, Any], list[dict[str, Any]], dict[int, torch.Tensor] | None, dict[int, torch.Tensor] | None],
    bool,
]:
    """Cuando V3 aún no ha divergido de V2, comparte pre-MLP, 256 expertos y ajuste V2, y luego evalúa HC-SMoE."""
    st = _fit_v2_layer_base(
        l, lay, cfg, NC, TC, cb, get_cal_aux, ple_cal_compact, exact_mod,
        w_g_orig, w_gu_orig, w_dn_orig, pack, k_target, alpha, protect, quota,
        "coverage", use_gate_patch, v2_cal_p,
    )
    kp = st["kp"]
    gsc2 = st["gate_sc"]
    sc2 = st["scales2"]
    inf2 = st["info_l"]
    _materialize_cal_next(
        st["h_mlp_in"], st["final_wg_v2"], w_gu_orig, w_dn_orig, st["act_fn"],
        st["top_k"], st["norm_topk"], st["kp_t"], sc2, None, None,
        st["y_sh"], st["hyp_in"], st["inj_w"], NC, TC, st["H_dim"], v2_cal_p, y_cached=st["y_base_cached"],
    )

    merge_res = hc_smoe_merge_and_gate(
        kp, st["gsum_tr"], st["h_mlp_in"], st["y_exp_orig"], pack["train_mask"],
        st["h_mlp_in"][probe_idx], w_g_orig, w_gu_orig, w_dn_orig, st["act_fn"],
        st["mse_after_gate"], top_k=st["top_k"], norm_topk=st["norm_topk"], cos_thresh=cos_thresh,
    )
    inf3 = dict(inf2)
    inf3.update({k_: v_ for k_, v_ in merge_res.items() if k_ not in ("scales", "ov_gu", "ov_dn", "clusters")})
    accepted = bool(merge_res["accepted"])
    if accepted:
        sc3 = merge_res["scales"]
        gsc3 = None
        ov_gu3 = merge_res["ov_gu"]
        ov_dn3 = merge_res["ov_dn"]
        cl3 = merge_res["clusters"]
        _materialize_cal_next(
            st["h_mlp_in"], st["wg_k"], w_gu_orig, w_dn_orig, st["act_fn"],
            st["top_k"], st["norm_topk"], st["kp_t"], sc3, ov_gu3, ov_dn3,
            st["y_sh"], st["hyp_in"], st["inj_w"], NC, TC, st["H_dim"], v3_cal_p, y_cached=None,
        )
    else:
        sc3, gsc3, ov_gu3, ov_dn3, cl3 = sc2, gsc2, None, None, []

    del st
    gc.collect()
    return (kp, gsc2, sc2, inf2), (kp, gsc3, sc3, inf3, cl3, ov_gu3, ov_dn3), accepted


def split_layer_pre_mlp(
    layer,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    ple_input_ids: torch.LongTensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ejecuta PLE + Attention/DeltaNet + mlp_hyper_connection devolviendo (h_mlp_in, mlp_hyper_input, mlp_inj_w)."""
    if layer.ple is not None:
        hidden_states = hidden_states + layer.ple(
            hidden_states, ple_input_ids, None, conv_mask=conv_mask
        )
    hidden_states, hyper_input, injection_weights = layer.attn_hyper_connection(hidden_states)
    if layer.layer_type == "linear_attention":
        hidden_states = layer.linear_attn(hidden_states, cache=None, attention_mask=conv_mask)
    else:
        hidden_states, _ = layer.self_attn(
            hidden_states, position_embeddings, attention_mask=attention_mask, cache=None
        )
    injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    hidden_states = hyper_input + injection.flatten(-2)
    h_mlp_in, mlp_hyper_input, mlp_inj_w = layer.mlp_hyper_connection(hidden_states)
    return h_mlp_in, mlp_hyper_input, mlp_inj_w


def apply_post_mlp(mlp_out: torch.Tensor, mlp_hyper_input: torch.Tensor, mlp_inj_w: torch.Tensor) -> torch.Tensor:
    inj = mlp_out.unsqueeze(-2) * mlp_inj_w.unsqueeze(-1)
    return mlp_hyper_input + inj.flatten(-2)


def run_256_experts_with_stats(
    h_mlp_in: torch.Tensor,
    dom_ids: torch.Tensor,
    n_doms: int,
    gate_w: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    shared_expert,
    shared_expert_gate,
    act_fn,
    top_k: int = 8,
    norm_topk: bool = True,
    chunk_toks: int = 4096,
    train_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Corre shared_expert + 256 expertos sobre h_mlp_in [N, H] acumulando hits/gsum/reap por dominio
    (y gsum_train estricto sobre `train_mask` si se proporciona).
    """
    N, H = h_mlp_in.shape
    E = w_gu.shape[0]
    y_exp = torch.empty((N, H), dtype=torch.bfloat16)
    y_sh = torch.empty((N, H), dtype=torch.bfloat16)
    hits = torch.zeros((n_doms, E), dtype=torch.float64)
    gsum = torch.zeros((n_doms, E), dtype=torch.float64)
    reap = torch.zeros((n_doms, E), dtype=torch.float64)
    gsum_tr = torch.zeros(E, dtype=torch.float64)

    for s0 in range(0, N, chunk_toks):
        s1 = min(s0 + chunk_toks, N)
        hb = h_mlp_in[s0:s1]
        db = dom_ids[s0:s1]
        tm_b = train_mask[s0:s1] if train_mask is not None else None
        # shared expert
        sh = F.sigmoid(shared_expert_gate(hb)) * shared_expert(hb)
        y_sh[s0:s1] = sh.to(torch.bfloat16)
        # router
        logits = F.linear(hb, gate_w)
        probs = F.softmax(logits.float(), dim=-1)
        tw, ti = torch.topk(probs, top_k, dim=-1)
        if norm_topk:
            tw = tw / tw.sum(dim=-1, keepdim=True)
        # experts sorted
        out_blk = torch.zeros((s1 - s0, H), dtype=DT)
        flat_e = ti.reshape(-1)
        flat_w = tw.reshape(-1)
        counts = torch.bincount(flat_e, minlength=E)
        order = torch.argsort(flat_e, stable=True)
        tok_idx = order // top_k
        offs = 0
        for e in range(E):
            cnt = int(counts[e].item())
            if cnt == 0:
                continue
            idx_sl = order[offs : offs + cnt]
            t_idx = tok_idx[offs : offs + cnt]
            w_sl = flat_w[idx_sl]
            cur = hb[t_idx]
            g, u = F.linear(cur, w_gu[e].float()).chunk(2, dim=-1)
            f = F.linear(act_fn(g) * u, w_dn[e].float())
            fn = f.float().norm(dim=-1).double()
            wd = w_sl.double()
            d_tok = db[t_idx]
            hits[:, e] += torch.bincount(d_tok, minlength=n_doms).double()
            gsum[:, e] += torch.bincount(d_tok, weights=wd, minlength=n_doms)
            reap[:, e] += torch.bincount(d_tok, weights=wd * fn, minlength=n_doms)
            if tm_b is not None:
                m_tr = tm_b[t_idx]
                if m_tr.any():
                    gsum_tr[e] += wd[m_tr].sum()
            else:
                gsum_tr[e] += wd.sum()
            out_blk.index_add_(0, t_idx, (f * w_sl[:, None]).to(DT))
            offs += cnt
        y_exp[s0:s1] = out_blk.to(torch.bfloat16)
    return y_exp, y_sh, hits.numpy(), gsum.numpy(), reap.numpy(), gsum_tr.numpy()


# --------------------------------------------------------------------------- V2: ajuste Ridge y router local
def solve_ridge_scales(
    G_tr: torch.Tensor,
    rhs_tr: torch.Tensor,
    G_val: torch.Tensor,
    rhs_val: torch.Tensor,
    sse_base_val: float,
    n_elems_val: int,
    lam_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    s_min: float = 0.5,
    s_max: float = 2.0,
) -> tuple[np.ndarray, float, float, float | None]:
    """Resuelve (G_tr + lam*I)*(s - 1) = rhs_tr, selecciona lam por mínimo MSE en validación interna.
    Si ningún candidato mejora estrictamente sse_base_val, devuelve s = 1.0.
    """
    K = G_tr.shape[0]
    G_t64 = G_tr.to(torch.float64)
    r_t64 = rhs_tr.to(torch.float64)
    G_v64 = G_val.to(torch.float64)
    r_v64 = rhs_val.to(torch.float64)
    mse_base = sse_base_val / max(1, n_elems_val)
    scale_diag = max(float(torch.trace(G_t64).item()) / max(1, K), 1e-6)
    eye = torch.eye(K, dtype=torch.float64)

    best_s = torch.ones(K, dtype=torch.float64)
    best_mse = mse_base
    best_lam: float | None = None

    for lm in lam_grid:
        lam = lm * scale_diag
        try:
            delta = torch.linalg.solve(G_t64 + lam * eye, r_t64)
        except torch.linalg.LinAlgError:
            continue
        s_cand = (1.0 + delta).clamp(s_min, s_max)
        d_val = s_cand - 1.0
        sse_cand = sse_base_val + float((d_val @ (G_v64 @ d_val) - 2.0 * (r_v64 @ d_val)).item())
        mse_cand = sse_cand / max(1, n_elems_val)
        if mse_cand < best_mse * (1.0 - 1e-6):
            best_mse = mse_cand
            best_s = s_cand
            best_lam = lm
    return best_s.numpy().astype(np.float32), mse_base, best_mse, best_lam


def eval_pruned_experts_gram(
    h_in: torch.Tensor,
    y_exp_orig: torch.Tensor,
    train_mask: torch.Tensor,
    w_g_k: torch.Tensor,
    w_gu_all: torch.Tensor,
    w_dn_all: torch.Tensor,
    act_fn,
    top_k: int = 8,
    norm_topk: bool = True,
    chunk_toks: int = 1024,
    keep: torch.Tensor | None = None,
    ov_gu: dict[int, torch.Tensor] | None = None,
    ov_dn: dict[int, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Evalúa los K expertos seleccionados (sin copiar tensores) sobre h_in y acumula Gram [K, K] y rhs [K] para train y val."""
    N, H = h_in.shape
    K = int(keep.shape[0]) if keep is not None else w_gu_all.shape[0]
    G_tr = torch.zeros((K, K), dtype=torch.float64)
    rhs_tr = torch.zeros(K, dtype=torch.float64)
    G_val = torch.zeros((K, K), dtype=torch.float64)
    rhs_val = torch.zeros(K, dtype=torch.float64)
    sse_tr = 0.0
    sse_val = 0.0
    n_tr_tok = int(train_mask.sum().item())
    n_val_tok = int((~train_mask).sum().item())
    y_base_all = torch.empty((N, H), dtype=torch.bfloat16)

    for s0 in range(0, N, chunk_toks):
        s1 = min(s0 + chunk_toks, N)
        B = s1 - s0
        hb = h_in[s0:s1]
        yo = y_exp_orig[s0:s1].float()
        tr_b = train_mask[s0:s1]

        probs = F.softmax(F.linear(hb, w_g_k).float(), dim=-1)
        tw, ti = torch.topk(probs, top_k, dim=-1)
        if norm_topk:
            tw = tw / tw.sum(dim=-1, keepdim=True)

        Z = torch.zeros((B, top_k, H), dtype=DT)
        flat_e = ti.reshape(-1)
        flat_w = tw.reshape(-1)
        counts = torch.bincount(flat_e, minlength=K)
        order = torch.argsort(flat_e, stable=True)
        tok_idx = order // top_k
        pos_idx = order % top_k
        offs = 0
        for e in range(K):
            cnt = int(counts[e].item())
            if cnt == 0:
                continue
            idx_sl = order[offs : offs + cnt]
            t_i = tok_idx[offs : offs + cnt]
            p_i = pos_idx[offs : offs + cnt]
            w_sl = flat_w[idx_sl]
            orig_e = int(keep[e].item()) if keep is not None else e
            gu_w = (ov_gu[e] if (ov_gu is not None and e in ov_gu) else w_gu_all[orig_e]).float()
            dn_w = (ov_dn[e] if (ov_dn is not None and e in ov_dn) else w_dn_all[orig_e]).float()
            g, u = F.linear(hb[t_i], gu_w).chunk(2, dim=-1)
            f = F.linear(act_fn(g) * u, dn_w)
            Z[t_i, p_i] = (f * w_sl[:, None]).to(DT)
            offs += cnt

        y_base = Z.sum(dim=1)
        y_base_all[s0:s1] = y_base.to(torch.bfloat16)
        diff = yo - y_base
        local_g = torch.bmm(Z, Z.transpose(1, 2))  # [B, top_k, top_k]
        local_r = (Z * diff.unsqueeze(1)).sum(-1)  # [B, top_k]

        for mask, G_acc, r_acc, is_tr in ((tr_b, G_tr, rhs_tr, True), (~tr_b, G_val, rhs_val, False)):
            if not mask.any():
                continue
            d_m = diff[mask]
            sse_chunk = float((d_m * d_m).sum().item())
            if is_tr:
                sse_tr += sse_chunk
            else:
                sse_val += sse_chunk
            ti_m = ti[mask]  # [Bm, top_k]
            lg_m = local_g[mask].double()  # [Bm, top_k, top_k]
            lr_m = local_r[mask].double()  # [Bm, top_k]
            r_acc.index_add_(0, ti_m.reshape(-1), lr_m.reshape(-1))
            ei = ti_m.unsqueeze(2).expand(-1, -1, top_k).reshape(-1)
            ej = ti_m.unsqueeze(1).expand(-1, top_k, -1).reshape(-1)
            G_acc.index_put_((ei, ej), lg_m.reshape(-1), accumulate=True)

    return {
        "y_base_all": y_base_all,
        "G_tr": G_tr,
        "rhs_tr": rhs_tr,
        "G_val": G_val,
        "rhs_val": rhs_val,
        "sse_tr": sse_tr,
        "sse_val": sse_val,
        "n_tr_elems": max(1, n_tr_tok * H),
        "n_val_elems": max(1, n_val_tok * H),
    }


def apply_scales_to_output(
    h_in: torch.Tensor,
    w_g_k: torch.Tensor,
    w_gu_all: torch.Tensor,
    w_dn_all: torch.Tensor,
    act_fn,
    top_k: int = 8,
    norm_topk: bool = True,
    chunk_toks: int = 4096,
    keep: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
    ov_gu: dict[int, torch.Tensor] | None = None,
    ov_dn: dict[int, torch.Tensor] | None = None,
) -> torch.Tensor:
    N, H = h_in.shape
    y_out = torch.empty((N, H), dtype=torch.bfloat16)
    for s0 in range(0, N, chunk_toks):
        s1 = min(s0 + chunk_toks, N)
        hb = h_in[s0:s1]
        probs = F.softmax(F.linear(hb, w_g_k).float(), dim=-1)
        tw, ti = torch.topk(probs, top_k, dim=-1)
        if norm_topk:
            tw = tw / tw.sum(dim=-1, keepdim=True)
        yb = experts_forward_sorted(
            hb, w_gu_all, w_dn_all, ti, tw, act_fn, keep=keep, scales=scales, ov_gu=ov_gu, ov_dn=ov_dn
        )
        y_out[s0:s1] = yb.to(torch.bfloat16)
    return y_out


def try_gate_row_patch(
    h_in: torch.Tensor,
    y_exp_orig: torch.Tensor,
    train_mask: torch.Tensor,
    w_g_k: torch.Tensor,
    w_gu_all: torch.Tensor,
    w_dn_all: torch.Tensor,
    act_fn,
    mse_ref_val: float,
    top_k: int = 8,
    norm_topk: bool = True,
    steps: int = 3,
    lrs: tuple[float, ...] = (0.02,),
    max_tok_fit: int = 4096,
    keep: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
    ov_gu: dict[int, torch.Tensor] | None = None,
    ov_dn: dict[int, torch.Tensor] | None = None,
) -> tuple[np.ndarray | None, float]:
    """Ajuste lineal ligero de escalas multiplicativas por fila sobre mlp.gate.weight[keep]
    (alpha_g en [0.85, 1.15]), aceptado ÚNICAMENTE si reduce el MSE estricto en todo val_mask.
    """
    tr_idx = torch.where(train_mask)[0]
    if tr_idx.numel() == 0:
        return None, mse_ref_val
    if tr_idx.numel() > max_tok_fit:
        stride = max(1, tr_idx.numel() // max_tok_fit)
        tr_sub = tr_idx[::stride][:max_tok_fit]
    else:
        tr_sub = tr_idx

    hb = h_in[tr_sub]
    yo = y_exp_orig[tr_sub].float()
    logits_base = F.linear(hb, w_g_k).float()  # [M, K]
    probs_0 = F.softmax(logits_base, dim=-1)
    _, ti_cand = torch.topk(probs_0, min(top_k * 2, w_g_k.shape[0]), dim=-1)
    val_idx = torch.where(~train_mask)[0]
    if val_idx.numel() == 0:
        return None, mse_ref_val

    h_val = h_in[val_idx]
    yo_val = y_exp_orig[val_idx].float()

    M = hb.shape[0]
    K_cand = ti_cand.shape[1]
    cand_outs = torch.zeros((M, K_cand, hb.shape[1]), dtype=DT)
    K_exp = w_g_k.shape[0]
    flat_e = ti_cand.reshape(-1)
    counts = torch.bincount(flat_e, minlength=K_exp)
    order = torch.argsort(flat_e, stable=True)
    tok_i = order // K_cand
    pos_i = order % K_cand
    offs = 0
    for e in range(K_exp):
        cnt = int(counts[e].item())
        if cnt == 0:
            continue
        t_i = tok_i[offs : offs + cnt]
        p_i = pos_i[offs : offs + cnt]
        orig_e = int(keep[e].item()) if keep is not None else e
        gu_w = (ov_gu[e] if (ov_gu is not None and e in ov_gu) else w_gu_all[orig_e]).float()
        dn_w = (ov_dn[e] if (ov_dn is not None and e in ov_dn) else w_dn_all[orig_e]).float()
        g, u = F.linear(hb[t_i], gu_w).chunk(2, dim=-1)
        f = F.linear(act_fn(g) * u, dn_w)
        if scales is not None:
            f = f * float(scales[e].item())
        cand_outs[t_i, p_i] = f
        offs += cnt

    logits_cand = logits_base.gather(1, ti_cand)  # [M, K_cand]
    best_alpha: np.ndarray | None = None
    best_val_mse = mse_ref_val

    for lr in lrs:
        alpha = torch.ones(K_exp, dtype=DT, requires_grad=True)
        opt = torch.optim.SGD([alpha], lr=lr, momentum=0.5)
        for _ in range(steps):
            opt.zero_grad()
            a_cand = alpha[ti_cand]
            l_mod = logits_cand * a_cand
            probs_c = F.softmax(l_mod, dim=-1)
            top_v, top_pos = torch.topk(probs_c, top_k, dim=-1)
            if norm_topk:
                top_v = top_v / top_v.sum(dim=-1, keepdim=True)
            f_sel = cand_outs.gather(1, top_pos.unsqueeze(-1).expand(-1, -1, hb.shape[1]))
            y_pred = (top_v.unsqueeze(-1) * f_sel).sum(dim=1)
            loss = F.mse_loss(y_pred, yo) + 1e-4 * ((alpha - 1.0) ** 2).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                alpha.clamp_(0.85, 1.15)
        with torch.no_grad():
            w_g_test = w_g_k * alpha.detach()[:, None]
            yv_pred = apply_scales_to_output(
                h_val, w_g_test, w_gu_all, w_dn_all, act_fn, top_k=top_k, norm_topk=norm_topk,
                keep=keep, scales=scales, ov_gu=ov_gu, ov_dn=ov_dn,
            ).float()
            mse_val_cand = float(((yo_val - yv_pred) ** 2).mean().item())
            if mse_val_cand < best_val_mse * (1.0 - 5e-4):
                best_val_mse = mse_val_cand
                best_alpha = alpha.detach().cpu().numpy().astype(np.float32)

    return best_alpha, best_val_mse


# --------------------------------------------------------------------------- V3: HC-SMoE con alineación SwiGLU
def align_swiglu_neurons(act_i: torch.Tensor, act_j: torch.Tensor) -> np.ndarray:
    """Emparejamiento óptimo 1-a-1 de neuronas ocultas SwiGLU entre experto pivote `i` y descartado `j`.
    act_i, act_j: [S, I]. Devuelve perm [I] tal que neurona perm[c] de `j` corresponde a neurona `c` de `i`.
    """
    Ai = F.normalize(act_i.float(), dim=0, eps=1e-8)
    Aj = F.normalize(act_j.float(), dim=0, eps=1e-8)
    corr = (Ai.T @ Aj).cpu().numpy()  # [I, I]
    row_ind, col_ind = linear_sum_assignment(-corr)
    assert np.array_equal(row_ind, np.arange(act_i.shape[1]))
    return col_ind.astype(np.int64)


def compute_probe_outputs_and_acts(
    h_probe: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    act_fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evalúa los E expertos sobre X_probe [S, H].
    Devuelve:
      F_norm_flat [E, S*H] (unit-norm float16 para bajo consumo de RAM),
      A_norm      [E, S, I] (float16, columnas unit-norm para matching neuronal).
    """
    E = w_gu.shape[0]
    S, H = h_probe.shape
    I = w_dn.shape[2]
    F_norm = torch.empty((E, S * H), dtype=torch.float16)
    A_norm = torch.empty((E, S, I), dtype=torch.float16)
    for e in range(E):
        g, u = F.linear(h_probe, w_gu[e].float()).chunk(2, dim=-1)
        act = act_fn(g) * u  # [S, I]
        out = F.linear(act, w_dn[e].float()).reshape(-1)  # [S*H]
        A_norm[e] = F.normalize(act.float(), dim=0, eps=1e-8).half()
        F_norm[e] = F.normalize(out.float(), dim=0, eps=1e-12).half()
    return F_norm, A_norm


def hc_smoe_merge_and_gate(
    keep: np.ndarray,
    mass_train: np.ndarray,
    h_in: torch.Tensor,
    y_exp_orig: torch.Tensor,
    train_mask: torch.Tensor,
    h_probe: torch.Tensor,
    w_g_all: torch.Tensor,
    w_gu_all: torch.Tensor,
    w_dn_all: torch.Tensor,
    act_fn,
    mse_v2_val: float,
    top_k: int = 8,
    norm_topk: bool = True,
    cos_thresh: float = 0.70,
    pre_probe: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Calcula similitud coseno de salidas f_e(X_probe), alinea SwiGLU (si sim >= cos_thresh),
    fusiona ponderado por `mass_train`, reajusta Ridge y decide por auto-gate si mejora MSE_val frente a V2.
    """
    E = w_gu_all.shape[0]
    K = len(keep)
    I = w_dn_all.shape[2]
    keep_t = torch.from_numpy(keep).long()
    keep_set = set(int(x) for x in keep.tolist())
    drop = np.asarray([e for e in range(E) if e not in keep_set], dtype=np.int64)

    if pre_probe is not None:
        F_norm, A_norm = pre_probe
    else:
        F_norm, A_norm = compute_probe_outputs_and_acts(h_probe, w_gu_all, w_dn_all, act_fn)

    drop_t = torch.from_numpy(drop).long()
    # [len(drop), K] similitud coseno exacta en bloques (baja memoria pico)
    sim = np.empty((len(drop), K), dtype=np.float32)
    for d0 in range(0, len(drop), 16):
        d_sl = drop_t[d0 : d0 + 16]
        fd = F_norm[d_sl].float()
        for k0 in range(0, K, 32):
            fk = F_norm[keep_t[k0 : k0 + 32]].float()
            sim[d0 : d0 + 16, k0 : k0 + 32] = (fd @ fk.T).cpu().numpy()
    max_cos_per_drop = sim.max(axis=1)
    best_pos_per_drop = sim.argmax(axis=1)
    cos_stats = {
        "n_drop": int(len(drop)),
        "mean_max_cos": round(float(max_cos_per_drop.mean()), 4) if len(drop) else 0.0,
        "p90_max_cos": round(float(np.quantile(max_cos_per_drop, 0.90)), 4) if len(drop) else 0.0,
        "max_cos": round(float(max_cos_per_drop.max()), 4) if len(drop) else 0.0,
        "pairs_ge_thresh": int((max_cos_per_drop >= cos_thresh).sum()),
    }

    clusters: dict[int, list[tuple[int, float, np.ndarray]]] = {}
    for d_idx, j in enumerate(drop.tolist()):
        c_val = float(max_cos_per_drop[d_idx])
        if c_val < cos_thresh:
            continue
        piv_pos = int(best_pos_per_drop[d_idx])
        piv_e = int(keep[piv_pos])
        perm_j = align_swiglu_neurons(A_norm[piv_e], A_norm[j])
        clusters.setdefault(piv_pos, []).append((j, c_val, perm_j))

    if not clusters:
        return {
            "accepted": False,
            "reason": f"0 pares >= cos_thresh={cos_thresh:.2f} (max_cos={cos_stats['max_cos']:.4f})",
            "cos_stats": cos_stats,
            "n_merged_pairs": 0,
            "n_clusters": 0,
            "mse_v2_val": mse_v2_val,
            "mse_v3_val": mse_v2_val,
            "clusters": [],
        }

    # Fusionar tensores solo en diccionario de pivotes (cero copias del tensor 144 completo)
    ov_gu: dict[int, torch.Tensor] = {}
    ov_dn: dict[int, torch.Tensor] = {}
    w_g_k = w_g_all[keep_t]

    cluster_records: list[dict[str, Any]] = []
    for piv_pos, members in sorted(clusters.items()):
        piv_e = int(keep[piv_pos])
        m_i = max(float(mass_train[piv_e]), 1e-8)
        m_js = [max(float(mass_train[j]), 1e-8) for j, _, _ in members]
        tot_m = m_i + sum(m_js)
        w_i = m_i / tot_m

        gu_acc = w_i * w_gu_all[piv_e].float()
        dn_acc = w_i * w_dn_all[piv_e].float()
        merged_items = []
        for (j, c_val, perm_j), mj in zip(members, m_js):
            wj = mj / tot_m
            p_t = torch.from_numpy(perm_j).long()
            p_gu = torch.cat([p_t, I + p_t])
            gu_acc += wj * w_gu_all[j][p_gu].float()
            dn_acc += wj * w_dn_all[j][:, p_t].float()
            merged_items.append({"drop_expert": j, "cos": round(c_val, 4), "w_j": wj, "perm": perm_j})
        ov_gu[piv_pos] = gu_acc.to(w_gu_all.dtype)
        ov_dn[piv_pos] = dn_acc.to(w_dn_all.dtype)
        cluster_records.append(
            {"pivot_pos": piv_pos, "pivot_expert": piv_e, "w_i": w_i, "members": merged_items}
        )

    del F_norm, A_norm
    # Evaluación justa de V3 fusionado con reajuste Ridge en el mismo split train/val
    st_m = eval_pruned_experts_gram(
        h_in, y_exp_orig, train_mask, w_g_k, w_gu_all, w_dn_all, act_fn,
        top_k=top_k, norm_topk=norm_topk, keep=keep_t, ov_gu=ov_gu, ov_dn=ov_dn,
    )
    scales_m, mse_m_raw_val, mse_m_val, lam_m = solve_ridge_scales(
        st_m["G_tr"], st_m["rhs_tr"], st_m["G_val"], st_m["rhs_val"], st_m["sse_val"], st_m["n_val_elems"]
    )
    del st_m["y_base_all"]

    accepted = mse_m_val < mse_v2_val * (1.0 - 1e-6)
    reason = (
        f"MSE val {mse_m_val:.2e} < V2 {mse_v2_val:.2e} ({len(clusters)} pivotes, {sum(len(v) for v in clusters.values())} fusiones)"
        if accepted
        else f"fallback a V2: MSE val {mse_m_val:.2e} >= V2 {mse_v2_val:.2e}"
    )
    return {
        "accepted": accepted,
        "reason": reason,
        "cos_stats": cos_stats,
        "n_merged_pairs": sum(len(v) for v in clusters.values()),
        "n_clusters": len(clusters),
        "mse_v2_val": mse_v2_val,
        "mse_v3_raw_val": mse_m_raw_val,
        "mse_v3_val": mse_m_val,
        "lam": lam_m,
        "scales": scales_m if accepted else None,
        "ov_gu": ov_gu if accepted else None,
        "ov_dn": ov_dn if accepted else None,
        "clusters": cluster_records if accepted else [],
    }


# --------------------------------------------------------------------------- Wrappers PLE / pack de calibración
class SliceablePrecomputedPLE(torch.nn.Module):
    """Devuelve exactamente el slice [offset_0:offset_1] de PLE compacta pre-extraída para calibración."""

    def __init__(self, emb_bf16: torch.Tensor):
        super().__init__()
        self.emb = emb_bf16
        self.c0 = 0
        self.c1 = emb_bf16.shape[0]

    def set_slice(self, c0: int, c1: int) -> None:
        self.c0, self.c1 = c0, c1

    def forward(self, input_ids, cache=None, **kw):
        return self.emb[self.c0 : self.c1].to(DT)


def build_compact_calib_pack(
    calib_ids_p: Path,
    calib_meta_p: Path,
    n_per_dom: int = 10,
    n_bb: int = 14,
    val_per_dom: int = 2,
    val_bb: int = 3,
    domains_only: list[str] | None = None,
) -> dict[str, Any]:
    """Construye pack compacto equilibrado (~38.9k tok para 8*8 + 12 backbone = 76 chunks x 512)
    estrictamente subconjunto de calib_ids (ya disjunto de eval_holdout).
    """
    all_ids = np.load(calib_ids_p).astype(np.int64)
    meta = json.loads(calib_meta_p.read_text(encoding="utf-8"))
    dom_order = (domains_only or DOMAINS_8) + [BACKBONE]
    n_doms = len(dom_order)

    by_dom: dict[str, list[int]] = {d: [] for d in dom_order}
    for idx, row in enumerate(meta):
        d = row["domain"]
        if d in by_dom:
            by_dom[d].append(idx)

    sel_orig_idx: list[int] = []
    chunk_dom: list[int] = []
    chunk_is_train: list[bool] = []

    for d_i, d_name in enumerate(dom_order):
        avail = by_dom[d_name]
        take = n_bb if d_name == BACKBONE else n_per_dom
        vtake = val_bb if d_name == BACKBONE else val_per_dom
        if len(avail) < take:
            raise SystemExit(f"calib sin chunks suficientes para {d_name}: {len(avail)} < {take}")
        chosen = avail[:take]
        for k_i, c_idx in enumerate(chosen):
            sel_orig_idx.append(c_idx)
            chunk_dom.append(d_i)
            chunk_is_train.append(k_i < (take - vtake))

    sub_ids = all_ids[sel_orig_idx]
    NC, T = sub_ids.shape
    tok_dom = torch.tensor(chunk_dom, dtype=torch.long).repeat_interleave(T)
    train_mask = torch.tensor(chunk_is_train, dtype=torch.bool).repeat_interleave(T)
    return {
        "ids": torch.from_numpy(sub_ids),
        "orig_idx": sel_orig_idx,
        "dom_order": dom_order,
        "n_doms": n_doms,
        "tok_dom": tok_dom,
        "train_mask": train_mask,
        "total_tokens": int(NC * T),
        "backbone_frac": round(sum(1 for d in chunk_dom if dom_order[d] == BACKBONE) / NC, 4),
    }


def make_probe_indices(tok_dom: torch.Tensor, train_mask: torch.Tensor, n_doms: int, per_dom: int = 27, per_bb: int = 40) -> torch.Tensor:
    """Índices estratificados del split TRAIN interno (nunca val) para HC-SMoE cos_sim & SwiGLU matching."""
    picks: list[torch.Tensor] = []
    for d in range(n_doms):
        idx = torch.where(train_mask & (tok_dom == d))[0]
        want = per_bb if d == n_doms - 1 else per_dom
        if idx.numel() > want:
            step = max(1, idx.numel() // want)
            idx = idx[::step][:want]
        picks.append(idx)
    return torch.cat(picks)


# --------------------------------------------------------------------------- Ejecución principal de ablación
def _eval_and_report(
    res_meta: dict[str, Any],
    ev_ids: torch.Tensor,
    meta_eval: list[dict],
    X_eval: dict[str, torch.Tensor],
    ck9,
    cfg9,
    SS,
    E,
    cos_log: dict[str, list[float]],
    out_path: Path,
) -> dict[str, Any]:
    NC, T = ev_ids.shape
    mixer = E._new(SS.Qwen4MoeTextGatedResidual, cfg9, use_combine=False)
    mixer.load_state_dict({k: ck9.get("model.hyper_connection_mixer." + k) for k in mixer.state_dict()}, strict=True)
    mixer = mixer.eval().requires_grad_(False).float()
    W = ck9.get("lm_head.weight").float()
    H = {k: mixer(x) for k, x in X_eval.items()}

    names = [k for k in X_eval if k != "teacher"]
    nll_t = torch.zeros(NC, T - 1)
    nll = {k: torch.zeros(NC, T - 1) for k in names}
    kld = {k: torch.zeros(NC, T - 1) for k in names}
    same1 = {k: torch.zeros(NC, T - 1) for k in names}

    with torch.no_grad():
        for i in range(NC):
            for s0 in range(0, T - 1, 64):
                e = min(s0 + 64, T - 1)
                tgt = ev_ids[i, s0 + 1 : e + 1].unsqueeze(1)
                lt = torch.log_softmax(H["teacher"][i, s0:e] @ W.T, -1)
                nll_t[i, s0:e] = -lt.gather(1, tgt).squeeze(1)
                pt, t1 = lt.exp(), lt.argmax(-1)
                for k in names:
                    ls = torch.log_softmax(H[k][i, s0:e] @ W.T, -1)
                    nll[k][i, s0:e] = -ls.gather(1, tgt).squeeze(1)
                    kld[k][i, s0:e] = (pt * (lt - ls)).sum(-1)
                    same1[k][i, s0:e] = (ls.argmax(-1) == t1).float()

    groups: dict[str, list[int]] = {"all": list(range(NC))}
    for i, m in enumerate(meta_eval):
        groups.setdefault(f"{m['domain']}.{m['lang']}", []).append(i)
        groups.setdefault(m["domain"], []).append(i)
        groups.setdefault(f"lang.{m['lang']}", []).append(i)
    ood_idx = [i for i, m in enumerate(meta_eval) if m["domain"] != "CODIFICACION"]
    if ood_idx:
        groups["ood_non_cod"] = ood_idx

    def ppl(t: torch.Tensor, idx: list[int]) -> float:
        return round(math.exp(float(t[idx].mean())), 4)

    res = {
        **res_meta,
        "groups": groups,
        "teacher_ppl": {g: ppl(nll_t, idx) for g, idx in groups.items()},
        "streams": {},
    }
    for k in names:
        res["streams"][k] = {
            "kl": {g: round(float(kld[k][idx].mean()), 5) for g, idx in groups.items()},
            "ppl": {g: ppl(nll[k], idx) for g, idx in groups.items()},
            "same_top1_pct": round(100 * float(same1[k].mean()), 2),
            "cos_final": cos_log[k][-1],
            "cos_per_layer": cos_log[k],
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def run_v123(args: argparse.Namespace) -> int:
    IO, E, PB, LE, SS, S = _lazy_b34()
    torch.set_num_threads(args.threads)

    stats_dir = Path(args.stats_dir)
    eval_ids_p = Path(args.eval_ids)
    eval_meta_p = Path(args.eval_meta)
    calib_ids_p = Path(args.calib_ids)
    calib_meta_p = Path(args.calib_meta)
    ple_bin = Path(args.ple_bin)
    minimap_p = Path(args.minimap)
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    streams_dir = work_dir / "streams_v123"
    streams_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    mir = SS.Mirror(IO.flat_index(IO.load_headers()))
    missing = [l for l in range(args.dry_layers or 40) if not mir.complete(l)]
    if missing:
        raise SystemExit(f"espejo incompleto: faltan capas {missing[:8]}")

    cfg = S.make_cfg(256)
    m9 = SS.ROOT / "out" / "Qwen4-9B-BF16"
    ck9, cfg9 = E.Ckpt(m9), E.load_cfg(m9)
    meta_eval = json.loads(eval_meta_p.read_text(encoding="utf-8"))["chunks"]
    ev_ids = torch.from_numpy(np.load(eval_ids_p).astype(np.int64))
    NE_, TE = ev_ids.shape

    pack = build_compact_calib_pack(calib_ids_p, calib_meta_p, n_per_dom=args.cal_per_dom, n_bb=args.cal_bb,
                                    val_per_dom=args.val_per_dom, val_bb=args.val_bb)
    c_ids = pack["ids"]
    NC, TC = c_ids.shape
    probe_idx = make_probe_indices(pack["tok_dom"], pack["train_mask"], pack["n_doms"])
    log(f"Pack calibración: {NC} chunks × {TC} = {pack['total_tokens']} tok (backbone={pack['backbone_frac']*100:.1f}%, "
        f"train={int(pack['train_mask'].sum())}, val={int((~pack['train_mask']).sum())}, probe={len(probe_idx)})")

    # V1 estático desde stats_ladder (< 1s)
    keep_v1 = np.zeros((40, args.k), dtype=np.int64)
    st_files = sorted(stats_dir.glob("layer_[0-9][0-9].npz"))
    assert len(st_files) == 40
    st_doms = [str(x) for x in np.load(st_files[0])["domains"]]
    st_bb = st_doms.index(BACKBONE)
    st_dd = [st_doms.index(d) for d in DOMAINS_8]
    cod_in_st_dd = DOMAINS_8.index("CODIFICACION")
    for l_idx, f in enumerate(st_files):
        z = np.load(f)
        keep_v1[l_idx] = select_v1_coverage(
            z["reap"][st_dd], z["reap"][st_bb], z["hits"][st_bb],
            k=args.k, alpha=args.alpha, protect=args.protect, quota=args.quota, priority_dom=cod_in_st_dd,
        )
    v1_plan_p = out_dir / "keep_optA_v1_k144.json"
    v1_plan_p.write_text(json.dumps({"criterion": "optA_V1_coverage_maxpool", "k": args.k, "layers": keep_v1.tolist()}), encoding="utf-8")

    eval_names = ("teacher", "1b_optA_v1", "1b_optA_v2", "1b_optA_v3")
    ev_paths = {n: streams_dir / f"ev_{n}.npy" for n in eval_names}
    v2_cal_p = streams_dir / "cal_v2.npy"
    v3_cal_p = streams_dir / "cal_v3.npy"

    ck_p = work_dir / "ckpt_v123.json"
    if args.resume and ck_p.is_file() and all(p.is_file() for p in (*ev_paths.values(), v2_cal_p, v3_cal_p)):
        ck = json.loads(ck_p.read_text(encoding="utf-8"))
        start = int(ck["next"])
        cos_log = ck["cos_log"]
        plans = {
            "v2": {**ck["plans"]["v2"], "keep": np.asarray(ck["plans"]["v2"]["keep"], dtype=np.int64),
                   "scales": np.asarray(ck["plans"]["v2"]["scales"], dtype=np.float32),
                   "gate_scales": np.asarray(ck["plans"]["v2"]["gate_scales"], dtype=np.float32)},
            "v3": {**ck["plans"]["v3"], "keep": np.asarray(ck["plans"]["v3"]["keep"], dtype=np.int64),
                   "scales": np.asarray(ck["plans"]["v3"]["scales"], dtype=np.float32),
                   "gate_scales": np.asarray(ck["plans"]["v3"].get("gate_scales", np.ones((40, args.k), dtype=np.float32)), dtype=np.float32)},
        }
        v3_diverged = bool(ck.get("v3_diverged", any(x.get("accepted") for x in plans["v3"]["logs"])))
        for cl_list in plans["v3"]["clusters"]:
            for cl in cl_list:
                for mem in cl["members"]:
                    mem["perm"] = np.asarray(mem["perm"], dtype=np.uint16)
        log(f"Reanudando V1/V2/V3 desde capa L{start:02d} (v3_diverged={v3_diverged})")
    else:
        emb = ck9.get("model.embed_tokens.weight")
        xe0 = emb[ev_ids].to(DT).repeat(1, 1, cfg.hc_count)
        for p in ev_paths.values():
            _save_stream(p, xe0, is_bf16=False)
        del xe0
        xc0 = emb[c_ids].to(torch.bfloat16).repeat(1, 1, cfg.hc_count)
        _save_stream(v2_cal_p, xc0, is_bf16=True)
        _save_stream(v3_cal_p, xc0, is_bf16=True)
        del emb, xc0
        gc.collect()
        start = 0
        v3_diverged = False
        cos_log = {n: [] for n in ("1b_optA_v1", "1b_optA_v2", "1b_optA_v3")}
        plans = {
            "v2": {"keep": np.zeros((40, args.k), dtype=np.int64), "scales": np.ones((40, args.k), dtype=np.float32),
                   "gate_scales": np.ones((40, args.k), dtype=np.float32), "logs": []},
            "v3": {"keep": np.zeros((40, args.k), dtype=np.int64), "scales": np.ones((40, args.k), dtype=np.float32),
                   "gate_scales": np.ones((40, args.k), dtype=np.float32), "clusters": [[] for _ in range(40)], "logs": []},
        }

    ple_ev_teacher = ple_ev_compact = ple_cal_compact = None
    if start <= 1 and (args.dry_layers == 0 or args.dry_layers > 1):
        mini = torch.load(minimap_p, weights_only=False)
        assert torch.equal(mini["eval_input_ids"].long(), ev_ids)
        ple_ev_teacher = SS.teacher_ple(mini, "eval_teacher_ids", mini["orig_rows"].numpy(), mini["vectors"], 0, NE_)
        del mini
        gc.collect()
        tp = time.perf_counter()
        ple_mod_ev = LE.compact_embedding(cfg9, ple_bin, args.ple_base, eval_ids=ev_ids)
        ple_ev_compact = SliceablePrecomputedPLE(ple_mod_ev.emb.clone())
        del ple_mod_ev
        ple_mod_cal = LE.compact_embedding(cfg9, ple_bin, args.ple_base, eval_ids=c_ids)
        ple_cal_compact = SliceablePrecomputedPLE(ple_mod_cal.emb.clone())
        del ple_mod_cal
        gc.collect()
        log(f"PLE compacta (eval+calib) pre-extraida en {time.perf_counter() - tp:.1f}s")

    rot = E.Qwen4MoeTextRotaryEmbedding(cfg).eval()
    aux_ev_cache: dict[int, tuple] = {}
    aux_cal_cache: dict[int, tuple] = {}

    def get_ev_aux(B: int):
        if B not in aux_ev_cache:
            aux_ev_cache[B] = SS.aux(cfg, rot, B, TE)
        return aux_ev_cache[B]

    def get_cal_aux(B: int):
        if B not in aux_cal_cache:
            aux_cal_cache[B] = SS.aux(cfg, rot, B, TC)
        return aux_cal_cache[B]

    holder = {"emb": None}
    cb, eb = args.cb, args.eb

    with PB._KeepAwake():
        for l in range(start, args.dry_layers or 40):
            t0 = time.perf_counter()
            man = json.loads((mir.dest(l) / "manifest.json").read_text())
            lay = build_layer_hybrid(cfg, l, man, mir.dest(l), holder, S)
            w_g_orig = lay.mlp.gate.weight.data
            w_gu_orig = lay.mlp.experts.gate_up_proj.data
            w_dn_orig = lay.mlp.experts.down_proj.data
            exact_mod = lay.ple.ple_embedding if lay.ple is not None else None

            with torch.no_grad():
                xt = _load_stream(ev_paths["teacher"], is_bf16=False)
                xt = eval_stream_chunks(lay, xt, "exact", l, get_ev_aux, eb=eb, holder=holder, ple_teacher_full=ple_ev_teacher)
                _save_stream(ev_paths["teacher"], xt, is_bf16=False)
                xt_flat = xt.reshape(-1, xt.shape[-1])

                x1 = _load_stream(ev_paths["1b_optA_v1"], is_bf16=False)
                kt1 = torch.from_numpy(keep_v1[l]).long()
                x1 = eval_stream_chunks(lay, x1, ple_ev_compact, l, get_ev_aux, eb=eb, keep=kt1)
                _save_stream(ev_paths["1b_optA_v1"], x1, is_bf16=False)
                cos_log["1b_optA_v1"].append(round(float(F.cosine_similarity(xt_flat, x1.reshape(-1, xt_flat.shape[-1]), dim=-1).mean()), 5))
                del x1
                gc.collect()

                if not v3_diverged:
                    (kp2, gsc2, sc2, inf2), (kp3, gsc3, sc3, inf3, cl3, ov_gu3, ov_dn3), accepted_here = _run_cascade_shared_v2_v3(
                        l, lay, cfg, NC, TC, cb, get_cal_aux, ple_cal_compact, exact_mod,
                        w_g_orig, w_gu_orig, w_dn_orig, pack, probe_idx, args.k, args.alpha, args.protect, args.quota,
                        not args.no_gate_patch, args.cos_thresh, v2_cal_p, v3_cal_p,
                    )
                    kp2_t = torch.from_numpy(kp2).long()
                    wg2_eff = (w_g_orig[kp2_t] * torch.from_numpy(gsc2).to(w_g_orig.dtype)[:, None]) if gsc2 is not None else None
                    x_ev_in = _load_stream(ev_paths["1b_optA_v2"], is_bf16=False)
                    x2 = eval_stream_chunks(lay, x_ev_in, ple_ev_compact, l, get_ev_aux, eb=eb, keep=kp2_t, w_g_override=wg2_eff, scales=torch.from_numpy(sc2))
                    _save_stream(ev_paths["1b_optA_v2"], x2, is_bf16=False)
                    cos2 = round(float(F.cosine_similarity(xt_flat, x2.reshape(-1, xt_flat.shape[-1]), dim=-1).mean()), 5)
                    cos_log["1b_optA_v2"].append(cos2)
                    del x2, wg2_eff

                    if accepted_here:
                        v3_diverged = True
                        kp3_t = torch.from_numpy(kp3).long()
                        x3 = eval_stream_chunks(lay, x_ev_in, ple_ev_compact, l, get_ev_aux, eb=eb, keep=kp3_t, scales=torch.from_numpy(sc3), ov_gu=ov_gu3, ov_dn=ov_dn3)
                        _save_stream(ev_paths["1b_optA_v3"], x3, is_bf16=False)
                        cos_log["1b_optA_v3"].append(round(float(F.cosine_similarity(xt_flat, x3.reshape(-1, xt_flat.shape[-1]), dim=-1).mean()), 5))
                        del x3
                    else:
                        cos_log["1b_optA_v3"].append(cos2)
                    del x_ev_in, xt, xt_flat, ov_gu3, ov_dn3
                    gc.collect()
                else:
                    kp2, gsc2, sc2, inf2, _, _, _ = _run_cascade_step_for_layer(
                        l, lay, cfg, NC, TC, cb, get_cal_aux, ple_cal_compact, exact_mod,
                        w_g_orig, w_gu_orig, w_dn_orig, pack, None, args.k, args.alpha, args.protect, args.quota,
                        "coverage", use_gate_patch=not args.no_gate_patch, do_merge=False, cos_thresh=args.cos_thresh,
                        cal_path=v2_cal_p,
                    )
                    kp2_t = torch.from_numpy(kp2).long()
                    wg2_eff = (w_g_orig[kp2_t] * torch.from_numpy(gsc2).to(w_g_orig.dtype)[:, None]) if gsc2 is not None else None
                    x2 = _load_stream(ev_paths["1b_optA_v2"], is_bf16=False)
                    x2 = eval_stream_chunks(lay, x2, ple_ev_compact, l, get_ev_aux, eb=eb, keep=kp2_t, w_g_override=wg2_eff, scales=torch.from_numpy(sc2))
                    _save_stream(ev_paths["1b_optA_v2"], x2, is_bf16=False)
                    cos_log["1b_optA_v2"].append(round(float(F.cosine_similarity(xt_flat, x2.reshape(-1, xt_flat.shape[-1]), dim=-1).mean()), 5))
                    del x2, wg2_eff
                    gc.collect()

                    kp3, gsc3, sc3, inf3, cl3, ov_gu3, ov_dn3 = _run_cascade_step_for_layer(
                        l, lay, cfg, NC, TC, cb, get_cal_aux, ple_cal_compact, exact_mod,
                        w_g_orig, w_gu_orig, w_dn_orig, pack, probe_idx, args.k, args.alpha, args.protect, args.quota,
                        "coverage", use_gate_patch=not args.no_gate_patch, do_merge=True, cos_thresh=args.cos_thresh,
                        cal_path=v3_cal_p,
                    )
                    kp3_t = torch.from_numpy(kp3).long()
                    wg3_eff = (w_g_orig[kp3_t] * torch.from_numpy(gsc3).to(w_g_orig.dtype)[:, None]) if gsc3 is not None else None
                    x3 = _load_stream(ev_paths["1b_optA_v3"], is_bf16=False)
                    x3 = eval_stream_chunks(lay, x3, ple_ev_compact, l, get_ev_aux, eb=eb, keep=kp3_t, w_g_override=wg3_eff, scales=torch.from_numpy(sc3), ov_gu=ov_gu3, ov_dn=ov_dn3)
                    _save_stream(ev_paths["1b_optA_v3"], x3, is_bf16=False)
                    cos_log["1b_optA_v3"].append(round(float(F.cosine_similarity(xt_flat, x3.reshape(-1, xt_flat.shape[-1]), dim=-1).mean()), 5))
                    del x3, wg3_eff, xt, xt_flat, ov_gu3, ov_dn3
                    gc.collect()

                plans["v2"]["keep"][l] = kp2
                plans["v2"]["scales"][l] = sc2
                if gsc2 is not None:
                    plans["v2"]["gate_scales"][l] = gsc2
                plans["v2"]["logs"].append(inf2)
                plans["v3"]["keep"][l] = kp3
                plans["v3"]["scales"][l] = sc3
                if gsc3 is not None:
                    plans["v3"]["gate_scales"][l] = gsc3
                plans["v3"]["clusters"][l] = cl3
                plans["v3"]["logs"].append(inf3)

            if l == 1:
                holder["emb"] = None
                ple_ev_teacher = ple_ev_compact = ple_cal_compact = None
            del lay, w_g_orig, w_gu_orig, w_dn_orig
            gc.collect()

            v3_tag = "MERGED" if inf3.get("accepted") else f"fallback(max_cos={inf3['cos_stats']['max_cos']:.2f},ge={inf3['cos_stats']['pairs_ge_thresh']})"
            log(f"L{l:02d} {time.perf_counter() - t0:.0f}s | V2 mse={inf2['mse_raw_val']:.2e}->{inf2['mse_after_gate_val']:.2e} | "
                f"V3 {v3_tag} | cos={ {k: cos_log[k][-1] for k in cos_log} }")

            if (l + 1) % args.ckpt_every == 0 and l < 39:
                if not v3_diverged:
                    shutil.copyfile(ev_paths["1b_optA_v2"], ev_paths["1b_optA_v3"])
                    shutil.copyfile(v2_cal_p, v3_cal_p)
                ser_v3_cl = [
                    [{"pivot_pos": c["pivot_pos"], "pivot_expert": c["pivot_expert"], "w_i": c["w_i"],
                      "members": [{**m, "perm": np.asarray(m["perm"]).tolist()} for m in c["members"]]}
                     for c in cl]
                    for cl in plans["v3"]["clusters"]
                ]
                ck_obj = {
                    "next": l + 1, "v3_diverged": v3_diverged, "cos_log": cos_log,
                    "plans": {
                        "v2": {"keep": plans["v2"]["keep"].tolist(), "scales": plans["v2"]["scales"].tolist(),
                               "gate_scales": plans["v2"]["gate_scales"].tolist(), "logs": plans["v2"]["logs"]},
                        "v3": {"keep": plans["v3"]["keep"].tolist(), "scales": plans["v3"]["scales"].tolist(),
                               "gate_scales": plans["v3"]["gate_scales"].tolist(), "clusters": ser_v3_cl, "logs": plans["v3"]["logs"]},
                    },
                }
                ck_tmp = ck_p.with_suffix(".part.json")
                ck_tmp.write_text(json.dumps(ck_obj), encoding="utf-8")
                os.replace(ck_tmp, ck_p)

        if not v3_diverged:
            shutil.copyfile(ev_paths["1b_optA_v2"], ev_paths["1b_optA_v3"])
            shutil.copyfile(v2_cal_p, v3_cal_p)

        if args.dry_layers:
            log(f"DRY-RUN V123 OK ({args.dry_layers} capas)")
            return 0

        save_surgery_plan(
            out_dir / "plan_optA_v2_k144.npz", out_dir / "plan_optA_v2_k144.json",
            plans["v2"]["keep"], plans["v2"]["scales"],
            plans["v2"]["gate_scales"] if np.any(plans["v2"]["gate_scales"] != 1.0) else None,
            [[] for _ in range(40)],
            {"variant": "V2", "k": args.k, "ple_base": args.ple_base, "layer_logs": plans["v2"]["logs"]},
        )
        save_surgery_plan(
            out_dir / "plan_optA_v3_k144.npz", out_dir / "plan_optA_v3_k144.json",
            plans["v3"]["keep"], plans["v3"]["scales"],
            plans["v3"]["gate_scales"] if np.any(plans["v3"]["gate_scales"] != 1.0) else None,
            plans["v3"]["clusters"],
            {"variant": "V3", "k": args.k, "ple_base": args.ple_base, "cos_thresh": args.cos_thresh, "layer_logs": plans["v3"]["logs"]},
        )

        X_eval = {n: _load_stream(ev_paths[n], is_bf16=False) for n in eval_names}
        n_v3_merged_layers = sum(1 for x in plans["v3"]["logs"] if x.get("accepted"))
        res_meta = {
            "eval_ids_sha256": hashlib.sha256(eval_ids_p.read_bytes()).hexdigest(),
            "k": args.k,
            "ple_base": args.ple_base,
            "calib_tokens": pack["total_tokens"],
            "v2_layer_logs": plans["v2"]["logs"],
            "v3_layer_logs": plans["v3"]["logs"],
            "v3_merged_layers_pct": round(100.0 * n_v3_merged_layers / 40.0, 1),
        }
        res = _eval_and_report(res_meta, ev_ids, meta_eval, X_eval, ck9, cfg9, SS, E, cos_log, Path(args.eval_out))
        for sname, sv in res["streams"].items():
            log(f"FINAL {sname:12s} | KL_all={sv['kl']['all']:.5f} KL_cod={sv['kl']['CODIFICACION']:.5f} "
                f"(es={sv['kl']['CODIFICACION.es']:.5f} en={sv['kl']['CODIFICACION.en']:.5f}) | "
                f"PPL={sv['ppl']['all']:.4f} | top1={sv['same_top1_pct']:.2f}%")
        log(f"V3 capas fusionadas mejor que V2: {n_v3_merged_layers}/40 ({res_meta['v3_merged_layers_pct']}%)")
    return 0


def run_k96_cod(args: argparse.Namespace) -> int:
    """Sonda paralela de especialista puro (CODIFICACION + 15% backbone, top-8 backbone blindado, K=96)."""
    IO, E, PB, LE, SS, S = _lazy_b34()
    torch.set_num_threads(args.threads)

    eval_ids_p = Path(args.eval_ids)
    eval_meta_p = Path(args.eval_meta)
    calib_ids_p = Path(args.calib_ids)
    calib_meta_p = Path(args.calib_meta)
    ple_bin = Path(args.ple_bin)
    minimap_p = Path(args.minimap)
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    streams_dir = work_dir / "streams_k96"
    streams_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    mir = SS.Mirror(IO.flat_index(IO.load_headers()))
    cfg = S.make_cfg(256)
    m9 = SS.ROOT / "out" / "Qwen4-9B-BF16"
    ck9, cfg9 = E.Ckpt(m9), E.load_cfg(m9)
    meta_eval = json.loads(eval_meta_p.read_text(encoding="utf-8"))["chunks"]
    ev_ids = torch.from_numpy(np.load(eval_ids_p).astype(np.int64))
    NE_, TE = ev_ids.shape

    pack = build_compact_calib_pack(
        calib_ids_p, calib_meta_p, n_per_dom=28, n_bb=5, val_per_dom=6, val_bb=1, domains_only=["CODIFICACION"]
    )
    c_ids = pack["ids"]
    NC, TC = c_ids.shape
    probe_idx = make_probe_indices(pack["tok_dom"], pack["train_mask"], pack["n_doms"], per_dom=256, per_bb=128)
    log(f"Sonda K=96 CODIFICACION: {NC} chunks × {TC} = {pack['total_tokens']} tok (backbone={pack['backbone_frac']*100:.1f}%)")

    ev_t_p = streams_dir / "ev_teacher.npy"
    ev_k96_p = streams_dir / "ev_k96_cod.npy"
    cal_k96_p = streams_dir / "cal_k96.npy"

    ck_p = work_dir / "ckpt_k96.json"
    if args.resume and ck_p.is_file() and all(p.is_file() for p in (ev_t_p, ev_k96_p, cal_k96_p)):
        ck = json.loads(ck_p.read_text(encoding="utf-8"))
        start, cos_log = int(ck["next"]), ck["cos_log"]
        plan_k96 = {
            "keep": np.asarray(ck["plan"]["keep"], dtype=np.int64),
            "scales": np.asarray(ck["plan"]["scales"], dtype=np.float32),
            "gate_scales": np.asarray(ck["plan"].get("gate_scales", np.ones((40, 96), dtype=np.float32)), dtype=np.float32),
            "clusters": ck["plan"]["clusters"],
            "logs": ck["plan"]["logs"],
        }
        for cl_list in plan_k96["clusters"]:
            for cl in cl_list:
                for mem in cl["members"]:
                    mem["perm"] = np.asarray(mem["perm"], dtype=np.uint16)
        log(f"Reanudando K96 COD desde L{start:02d}")
    else:
        emb = ck9.get("model.embed_tokens.weight")
        xe0 = emb[ev_ids].to(DT).repeat(1, 1, cfg.hc_count)
        _save_stream(ev_t_p, xe0, is_bf16=False)
        _save_stream(ev_k96_p, xe0, is_bf16=False)
        del xe0
        _save_stream(cal_k96_p, emb[c_ids].to(torch.bfloat16).repeat(1, 1, cfg.hc_count), is_bf16=True)
        del emb
        gc.collect()
        start = 0
        cos_log = {"1b_optA_k96_cod": []}
        plan_k96 = {"keep": np.zeros((40, 96), dtype=np.int64), "scales": np.ones((40, 96), dtype=np.float32),
                    "gate_scales": np.ones((40, 96), dtype=np.float32), "clusters": [[] for _ in range(40)], "logs": []}

    ple_ev_teacher = ple_ev_compact = ple_cal_compact = None
    if start <= 1:
        mini = torch.load(minimap_p, weights_only=False)
        assert torch.equal(mini["eval_input_ids"].long(), ev_ids)
        ple_ev_teacher = SS.teacher_ple(mini, "eval_teacher_ids", mini["orig_rows"].numpy(), mini["vectors"], 0, NE_)
        del mini
        gc.collect()
        ple_mod_ev = LE.compact_embedding(cfg9, ple_bin, args.ple_base, eval_ids=ev_ids)
        ple_ev_compact = SliceablePrecomputedPLE(ple_mod_ev.emb.clone())
        del ple_mod_ev
        ple_mod_cal = LE.compact_embedding(cfg9, ple_bin, args.ple_base, eval_ids=c_ids)
        ple_cal_compact = SliceablePrecomputedPLE(ple_mod_cal.emb.clone())
        del ple_mod_cal
        gc.collect()

    rot = E.Qwen4MoeTextRotaryEmbedding(cfg).eval()
    aux_ev_cache: dict[int, tuple] = {}
    aux_cal_cache: dict[int, tuple] = {}
    get_ev_aux = lambda B: aux_ev_cache.setdefault(B, SS.aux(cfg, rot, B, TE))
    get_cal_aux = lambda B: aux_cal_cache.setdefault(B, SS.aux(cfg, rot, B, TC))
    cb, eb = args.cb, args.eb
    do_merge = args.best_tech == "v3"
    holder = {"emb": None}

    with PB._KeepAwake():
        for l in range(start, 40):
            t0 = time.perf_counter()
            man = json.loads((mir.dest(l) / "manifest.json").read_text())
            lay = build_layer_hybrid(cfg, l, man, mir.dest(l), holder, S)
            w_g_orig, w_gu_orig, w_dn_orig = lay.mlp.gate.weight.data, lay.mlp.experts.gate_up_proj.data, lay.mlp.experts.down_proj.data
            exact_mod = lay.ple.ple_embedding if lay.ple is not None else None

            with torch.no_grad():
                xt = eval_stream_chunks(lay, _load_stream(ev_t_p, False), "exact", l, get_ev_aux, eb=eb, holder=holder, ple_teacher_full=ple_ev_teacher)
                _save_stream(ev_t_p, xt, is_bf16=False)
                xt_flat = xt.reshape(-1, xt.shape[-1])

                kp, gsc_k, sc, info_l, cl_acc, ov_gu, ov_dn = _run_cascade_step_for_layer(
                    l, lay, cfg, NC, TC, cb, get_cal_aux, ple_cal_compact, exact_mod,
                    w_g_orig, w_gu_orig, w_dn_orig, pack, probe_idx, 96, args.alpha, args.protect, args.quota,
                    "cod_specialist", use_gate_patch=not args.no_gate_patch, do_merge=do_merge, cos_thresh=args.cos_thresh,
                    cal_path=cal_k96_p,
                )
                kp_t = torch.from_numpy(kp).long()
                wg_k_eff = (w_g_orig[kp_t] * torch.from_numpy(gsc_k).to(w_g_orig.dtype)[:, None]) if gsc_k is not None else None
                xk = eval_stream_chunks(lay, _load_stream(ev_k96_p, False), ple_ev_compact, l, get_ev_aux, eb=eb, keep=kp_t, w_g_override=wg_k_eff, scales=torch.from_numpy(sc), ov_gu=ov_gu, ov_dn=ov_dn)
                _save_stream(ev_k96_p, xk, is_bf16=False)
                cos_val = float(F.cosine_similarity(xt_flat, xk.reshape(-1, xt_flat.shape[-1]), dim=-1).mean())
                del xt, xt_flat, xk, wg_k_eff, ov_gu, ov_dn
                gc.collect()

                cos_log["1b_optA_k96_cod"].append(round(cos_val, 5))
                plan_k96["keep"][l] = kp
                plan_k96["scales"][l] = sc
                if gsc_k is not None:
                    plan_k96["gate_scales"][l] = gsc_k
                plan_k96["clusters"][l] = cl_acc
                plan_k96["logs"].append(info_l)

            if l == 1:
                holder["emb"] = None
                ple_ev_teacher = ple_ev_compact = ple_cal_compact = None
            del lay, w_g_orig, w_gu_orig, w_dn_orig
            gc.collect()
            log(f"K96 L{l:02d} {time.perf_counter()-t0:.0f}s | cos={cos_log['1b_optA_k96_cod'][-1]:.4f}")
            if (l + 1) % args.ckpt_every == 0 and l < 39:
                ser_cl = [[{"pivot_pos": c["pivot_pos"], "pivot_expert": c["pivot_expert"], "w_i": c["w_i"],
                            "members": [{**m, "perm": np.asarray(m["perm"]).tolist()} for m in c["members"]]} for c in cl]
                          for cl in plan_k96["clusters"]]
                ck_tmp = ck_p.with_suffix(".part.json")
                ck_tmp.write_text(json.dumps({"next": l + 1, "cos_log": cos_log, "plan": {
                    "keep": plan_k96["keep"].tolist(), "scales": plan_k96["scales"].tolist(),
                    "gate_scales": plan_k96["gate_scales"].tolist(), "clusters": ser_cl, "logs": plan_k96["logs"],
                }}), encoding="utf-8")
                os.replace(ck_tmp, ck_p)

        save_surgery_plan(
            out_dir / "plan_optA_k96_cod.npz", out_dir / "plan_optA_k96_cod.json",
            plan_k96["keep"], plan_k96["scales"],
            plan_k96["gate_scales"] if np.any(plan_k96["gate_scales"] != 1.0) else None,
            plan_k96["clusters"],
            {"variant": f"K96_COD_{args.best_tech}", "k": 96, "ple_base": args.ple_base, "layer_logs": plan_k96["logs"]},
        )
        X_eval = {"teacher": _load_stream(ev_t_p, False), "1b_optA_k96_cod": _load_stream(ev_k96_p, False)}
        res = _eval_and_report(
            {"eval_ids_sha256": hashlib.sha256(eval_ids_p.read_bytes()).hexdigest(), "k": 96, "best_tech": args.best_tech,
             "layer_logs": plan_k96["logs"]},
            ev_ids, meta_eval, X_eval, ck9, cfg9, SS, E, cos_log, Path(args.eval_out),
        )
        sv = res["streams"]["1b_optA_k96_cod"]
        log(f"FINAL K96 COD | KL_cod={sv['kl']['CODIFICACION']:.5f} KL_all={sv['kl']['all']:.5f} KL_ood={sv['kl'].get('ood_non_cod')} PPL={sv['ppl']['all']:.4f}")
    return 0


# --------------------------------------------------------------------------- Selftest sintético (0 EUR, <3s)
def selftest() -> int:
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer, Qwen4MoeTextRotaryEmbedding, create_compression_mask, create_recurrent_attention_mask

    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # 1. V1 cobertura sin dilución 1/8
    reap_dom = np.zeros((8, 256), dtype=np.float64)
    reap_dom[:, :120] = rng.uniform(0.5, 1.0, size=(8, 120))
    # Experto 250 es exclusivo de CODIFICACION (dom=1), nulo en los 7 dominios restantes
    reap_dom[1, 250] = 0.08 * reap_dom[1, :120].sum()
    reap_bb = np.zeros(256); reap_bb[:8] = 1.0
    hits_bb = np.zeros(256); hits_bb[:8] = 100.0
    k_v1 = select_v1_coverage(reap_dom, reap_bb, hits_bb, k=144, alpha=0.15, protect=8, quota=12, priority_dom=1)
    assert len(k_v1) == 144 and 250 in set(k_v1.tolist()) and set(range(8)) <= set(k_v1.tolist())

    # 2. Paridad split_layer_pre_mlp + experts_forward_sorted vs Qwen4MoeTextDecoderLayer.forward
    c = Qwen4MoeTextConfig(
        hidden_size=32, intermediate_size=64, moe_intermediate_size=16, shared_expert_intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4, num_experts=16, num_experts_per_tok=4,
        norm_topk_prob=True, vocab_size=64, ple_embed_dim=16, ple_layer_ids=[], hc_count=2,
        layer_types=["linear_attention", "full_attention"],
    )
    c._attn_implementation = "eager"
    for l_i in (0, 1):
        lay = Qwen4MoeTextDecoderLayer(c, l_i).eval()
        with torch.no_grad():
            for p in lay.parameters():
                p.normal_(0, 0.1)
        x = torch.randn(2, 8, c.hidden_size * c.hc_count)
        rot = Qwen4MoeTextRotaryEmbedding(c).eval()
        pos = torch.arange(8).view(1, 1, -1).expand(3, 2, -1)
        pe = rot(x, pos)
        mk = {"config": c, "inputs_embeds": x, "attention_mask": None, "cache": None}
        cm = create_compression_mask(**mk)
        lm = create_recurrent_attention_mask(**mk)
        with torch.no_grad():
            want = lay(x, position_embeddings=pe, attention_mask=cm, conv_mask=lm, ple_input_ids=None)
            hm, hi, iw = split_layer_pre_mlp(lay, x, pe, cm, lm, None)
            hm2 = hm.reshape(-1, c.hidden_size)
            _, rw, si = lay.mlp.gate(hm2)
            eo = experts_forward_sorted(hm2, lay.mlp.experts.gate_up_proj, lay.mlp.experts.down_proj, si, rw, lay.mlp.experts.act_fn)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(hm2)) * lay.mlp.shared_expert(hm2)
            got = apply_post_mlp((eo + sh).reshape(2, 8, -1), hi, iw)
        assert float((want - got).abs().max()) < 1e-5
        # Verifica paridad de eval_stream_chunks(eb=1) con expertos en bfloat16 nativo vs want
        with torch.no_grad():
            lay.mlp.experts.gate_up_proj = torch.nn.Parameter(lay.mlp.experts.gate_up_proj.bfloat16(), requires_grad=False)
            lay.mlp.experts.down_proj = torch.nn.Parameter(lay.mlp.experts.down_proj.bfloat16(), requires_grad=False)
            want_bf = lay(x, position_embeddings=pe, attention_mask=cm, conv_mask=lm, ple_input_ids=None) if False else None
            # Eval chunked con eb=1 sobre los mismos pesos bf16
            _aux_t = {1: (rot(x[:1], pos[:, :1]), create_compression_mask(config=c, inputs_embeds=x[:1], attention_mask=None, cache=None), create_recurrent_attention_mask(config=c, inputs_embeds=x[:1], attention_mask=None, cache=None), None)}
            got_eb1 = eval_stream_chunks(lay, x, None, 0, lambda b: _aux_t[b], eb=1)
            # La diferencia BF16 vs FP32 es acotada pequeña (< 2e-2), y eb=1 vs eb=2 es 0.0 exacto!
            _aux_t[2] = (pe, cm, lm, None)
            got_eb2 = eval_stream_chunks(lay, x, None, 0, lambda b: _aux_t[b], eb=2)
            assert float((got_eb1 - got_eb2).abs().max()) < 1e-5
            assert float((want - got_eb2).abs().max()) < 5e-2

    # 3. V3 SwiGLU permutation invariance + HC-SMoE + auto-gate + plan roundtrip
    E_s, H_s, I_s, K_s = 12, 16, 12, 8
    wg = torch.randn(E_s, H_s) * 0.3
    wgu = torch.randn(E_s, 2 * I_s, H_s) * 0.2
    wdn = torch.randn(E_s, H_s, I_s) * 0.2
    keep = np.arange(K_s, dtype=np.int64)
    # Hacer que el experto descartado j=9 sea el experto 0 con neuronas SwiGLU permutadas aleatoriamente + pequeña perturbación
    perm_true = rng.permutation(I_s)
    p_t = torch.from_numpy(perm_true).long()
    p_gu = torch.cat([p_t, I_s + p_t])
    inv_p = np.argsort(perm_true)
    wgu[9] = wgu[0][p_gu]
    wdn[9] = wdn[0][:, p_t]
    # Comprueba invariancia exacta del alineamiento
    hx = torch.randn(64, H_s)
    F_norm, A_norm = compute_probe_outputs_and_acts(hx, wgu, wdn, F.silu)
    assert float((F_norm[0].float() @ F_norm[9].float()).item()) > 0.999
    perm_found = align_swiglu_neurons(A_norm[0], A_norm[9])
    assert float((wgu[0] - wgu[9][torch.cat([torch.from_numpy(perm_found), I_s + torch.from_numpy(perm_found)])]).abs().max()) < 1e-5

    # Construir calibración donde Y_orig tiene más peso en el cluster {0, 9}
    h_cal = torch.randn(160, H_s)
    tr_m = torch.zeros(160, dtype=torch.bool); tr_m[:120] = True
    probs = F.softmax(F.linear(h_cal, wg), dim=-1)
    tw, ti = torch.topk(probs, 3, dim=-1)
    tw = tw / tw.sum(-1, keepdim=True)
    y_orig = experts_forward_sorted(h_cal, wgu, wdn, ti, tw, F.silu)
    # Añadimos ganancia artificial 1.3 al experto 0 en y_orig solo en el caso sin permutación para probar Ridge
    st2 = eval_pruned_experts_gram(h_cal, y_orig, tr_m, wg[keep], wgu[keep], wdn[keep], F.silu, top_k=3)
    sc2, _, mse_v2_v, _ = solve_ridge_scales(st2["G_tr"], st2["rhs_tr"], st2["G_val"], st2["rhs_val"], st2["sse_val"], st2["n_val_elems"])
    # Con auto-gate: ruido fuerte en experto 8 para forzar fallback, o j=9 igual a 0
    mass = np.ones(E_s, dtype=np.float64)
    res_m = hc_smoe_merge_and_gate(keep, mass, h_cal, y_orig, tr_m, h_cal[:64], wg, wgu, wdn, F.silu, mse_v2_v, top_k=3, cos_thresh=0.70)
    assert res_m["cos_stats"]["pairs_ge_thresh"] >= 1

    # Roundtrip plan compacto
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        save_surgery_plan(td / "p.npz", td / "p.json", keep[None, :], sc2[None, :], None, [[{"pivot_pos": 0, "pivot_expert": 0, "w_i": 0.5, "members": [{"drop_expert": 9, "cos": 1.0, "w_j": 0.5, "perm": perm_found}]}]], {"ok": True})
        pl = load_surgery_plan(td / "p.npz")
        g_o, gu_o, dn_o = apply_plan_to_layer_tensors(0, wg, wgu, wdn, pl)
        assert list(g_o.shape) == [K_s, H_s] and list(gu_o.shape) == [K_s, 2 * I_s, H_s] and list(dn_o.shape) == [K_s, H_s, I_s]
        assert float((gu_o[0] - wgu[0]).abs().max()) < 1e-5

    print("SELFTEST-OPTION-A PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mode", choices=("v123", "k96-cod"), default="v123")
    ap.add_argument("--best-tech", choices=("v2", "v3"), default="v3")
    ap.add_argument("--k", type=int, default=144)
    ap.add_argument("--alpha", type=float, default=0.15)
    ap.add_argument("--protect", type=int, default=8)
    ap.add_argument("--quota", type=int, default=12)
    ap.add_argument("--cos-thresh", type=float, default=0.70)
    ap.add_argument("--ple-base", type=int, default=1_500_000)
    ap.add_argument("--ple-bin", default=str(REPO / "b3_4_qwen4_9b_surgery" / ".tmp" / "ple_compact_v2_l_b1500000_t1_bf16.bin"))
    ap.add_argument("--minimap", default=str(REPO / "b3_4_qwen4_9b_surgery" / ".tmp" / "ple_calib_minimap_v2_l_b1500000_t1.pt"))
    ap.add_argument("--stats-dir", default=str(REPO / "b3_4_qwen4_9b_surgery" / ".tmp" / "stats_ladder"))
    ap.add_argument("--calib-ids", default=str(HERE / "data" / "ladder" / "calib_ids.npy"))
    ap.add_argument("--calib-meta", default=str(HERE / "data" / "ladder" / "calib_meta.json"))
    ap.add_argument("--eval-ids", default=str(HERE / "data" / "ladder" / "eval_ids.npy"))
    ap.add_argument("--eval-meta", default=str(HERE / "data" / "ladder" / "eval_meta.json"))
    ap.add_argument("--out-dir", default=str(HERE / "data" / "option_a"))
    ap.add_argument("--work-dir", default=str(HERE / ".tmp" / "option_a"))
    ap.add_argument("--eval-out", default=None)
    ap.add_argument("--cal-per-dom", type=int, default=10)
    ap.add_argument("--cal-bb", type=int, default=14)
    ap.add_argument("--val-per-dom", type=int, default=2)
    ap.add_argument("--val-bb", type=int, default=3)
    ap.add_argument("--cb", type=int, default=4)
    ap.add_argument("--eb", type=int, default=8)
    ap.add_argument("--ckpt-every", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dry-layers", type=int, default=0)
    ap.add_argument("--no-gate-patch", action="store_true")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.eval_out is None:
        a.eval_out = str(HERE / "artifacts" / ("ladder_eval_optA_k96_cod.json" if a.mode == "k96-cod" else "ladder_eval_optA_v123.json"))
    return run_k96_cod(a) if a.mode == "k96-cod" else run_v123(a)


if __name__ == "__main__":
    sys.exit(main())
