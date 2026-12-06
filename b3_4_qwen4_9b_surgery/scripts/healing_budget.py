#!/usr/bin/env python
"""Healing Nivel 1 — presupuesto de parametros, VRAM, FLOPs y coste (0 EUR, solo aritmetica local; no crea recursos).

Los conteos de parametros salen de las CABECERAS safetensors de out/Qwen4-9B-v2-BF16 (no se carga ningun tensor).
Todo lo demas son formulas explicitas con supuestos marcados como ESTIMACION: se calibran con el Gate 0 en la GPU.

  python healing_budget.py            # imprime las tablas y escribe artifacts/healing_n1_budget.json
"""
from __future__ import annotations

import json
import math
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "out" / "Qwen4-9B-v2-BF16"
GIB = 2**30

# ------------------------------------------------------------------ 1. parametros por grupo (medidos)
GROUPS = {
    "embed_tokens": r"^model\.embed_tokens",
    "lm_head": r"^lm_head",
    "ple_table": r"ple_embedding\.ngram_embedding",
    "ple_proj_norm_conv": r"\.ple\.(key_proj|value_proj|norm_|conv1d)",
    "routers": r"mlp\.gate\.weight",
    "shared_expert_gate": r"shared_expert_gate",
    "shared_expert_mlp": r"shared_expert\.",
    "experts_gate_up": r"experts\.gate_up_proj",
    "experts_down": r"experts\.down_proj",
    "hyper_connections": r"hyper_connection",
    "deltanet_in_qkv": r"linear_attn\.in_proj_qkv",
    "deltanet_in_z": r"linear_attn\.in_proj_z",
    "deltanet_in_ab": r"linear_attn\.in_proj_[ab]",
    "deltanet_out": r"linear_attn\.out_proj",
    "deltanet_misc": r"linear_attn\.(conv1d|A_log|dt_bias|norm)",
    "attn_qkvo": r"self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    "attn_norms": r"self_attn\.(q_norm|k_norm)",
    "qsa_indexer": r"indexer",
}


def read_shapes() -> dict[str, tuple[str, list[int]]]:
    idx = json.loads((V2 / "model.safetensors.index.json").read_text())["weight_map"]
    shapes: dict[str, tuple[str, list[int]]] = {}
    for f in sorted(set(idx.values())):
        with open(V2 / f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        shapes.update({k: (v["dtype"], v["shape"]) for k, v in h.items() if k != "__metadata__"})
    return shapes


def count_groups(shapes) -> dict[str, int]:
    out, seen = {}, set()
    for g, pat in GROUPS.items():
        n = 0
        for k, (dt, sh) in shapes.items():
            if k not in seen and re.search(pat, k):
                seen.add(k)
                n += math.prod(sh)
        out[g] = n
    left = [k for k in shapes if k not in seen and not k.endswith(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"))]
    assert not left, left[:5]
    return out


# ------------------------------------------------------------------ 2. LoRA (rangos propuestos)
H, I_MOE, I_SH, L_ALL, L_FULL, L_LIN, E = 2048, 512, 512, 40, 10, 30, 48
R_ATT, R_DN, R_EXP, R_SH = 16, 16, 16, 16


def lora_params() -> dict[str, int]:
    lr = lambda o, i, r: (o + i) * r  # noqa: E731
    attn = L_FULL * (lr(8192, H, R_ATT) + 2 * lr(512, H, R_ATT) + lr(H, 4096, R_ATT))      # q, k+v, o
    dn = L_LIN * (lr(8192, H, R_DN) + lr(4096, H, R_DN) + lr(H, 4096, R_DN))               # in_qkv, in_z, out
    exp = L_ALL * E * (lr(2 * I_MOE, H, R_EXP) + lr(H, I_MOE, R_EXP))                       # gate_up, down, rango por experto
    sh = L_ALL * (2 * lr(I_SH, H, R_SH) + lr(H, I_SH, R_SH))                                # gate, up, down del experto compartido
    return {"attn_qkvo": attn, "deltanet": dn, "experts_48": exp, "shared_expert": sh}


# ------------------------------------------------------------------ 3. memoria (formulas; ESTIMACION donde se indica)
def memory(par, lora, tokens_micro: int, ce_chunk: int, usable_gib: float) -> dict:
    full = par["ple_table"] + par["ple_proj_norm_conv"] + par["routers"] + par["shared_expert_gate"] + par["hyper_connections"]
    total = sum(par.values())
    frozen_bf16 = (total - full) * 2                                   # base congelada en BF16 (incluye indexer, embed, lm_head, expertos)
    # modelo en BF16 puro (misma numerica que el arnes de evaluacion) + maestro fp32 dentro del optimizador:
    # peso bf16 2 + maestro fp32 4 + grad bf16 2 + grad fp32 transitorio (peor caso) 4 + Adam m,v fp32 8 = 20 B/parametro
    full_state = full * 20
    lora_n = sum(lora.values())
    lora_state = lora_n * 20
    boundary = tokens_micro * 4 * H * 2 * L_ALL                        # checkpoint por capa: entrada [tokens, hc_count*hidden] BF16
    layer_peak = tokens_micro * 400 * 1024                             # ESTIMACION: ~400 KiB/token (MoE gather + DeltaNet/attn + HC) en recomputo
    ce = ce_chunk * 248_320 * (2 + 4 + 4)                              # logits bf16 + upcast fp32 + grad, un trozo
    lora_delta = 3 * (E * 2 * I_MOE * H + E * H * I_MOE) * 2           # delta materializado (gate_up+down) de UNA capa + grads, BF16
    ctx = 1.0 * GIB
    subtotal = frozen_bf16 + full_state + lora_state + boundary + layer_peak + ce + lora_delta + ctx
    frag = 0.12 * subtotal                                             # ESTIMACION: fragmentacion del allocator
    tot = subtotal + frag
    return {
        "tokens_micro": tokens_micro, "usable_gib": usable_gib,
        "frozen_bf16_gib": frozen_bf16 / GIB, "full_trained_state_gib": full_state / GIB, "lora_state_gib": lora_state / GIB,
        "boundary_act_gib": boundary / GIB, "layer_peak_gib_est": layer_peak / GIB, "ce_chunk_gib": ce / GIB,
        "lora_delta_gib": lora_delta / GIB, "cuda_ctx_gib": ctx / GIB, "fragmentation_gib_est": frag / GIB,
        "total_gib_est": tot / GIB, "headroom_gib": usable_gib - tot / GIB, "fits": tot / GIB < usable_gib * 0.92,
    }


# ------------------------------------------------------------------ 4. FLOPs y coste
def flops_per_token(par, lora) -> dict:
    # parametros que hacen matmul por token: lm_head, DeltaNet, attn, expertos compartidos, 8/48 de los routed, HC (low-rank), PLE proj
    exp = par["experts_gate_up"] + par["experts_down"]
    active = (par["lm_head"] + par["deltanet_in_qkv"] + par["deltanet_in_z"] + par["deltanet_in_ab"] + par["deltanet_out"] + par["attn_qkvo"]
              + par["shared_expert_mlp"] + exp * 8 / E + par["hyper_connections"] + par["ple_proj_norm_conv"] + par["routers"])
    attn_mix = L_FULL * 4 * 2048 * 16 * 256 / 2                        # QK^T y PV causales a T=2048 (ESTIMACION de orden de magnitud)
    fwd = 2 * active + attn_mix
    wgrad_full = 2 * (par["hyper_connections"] + par["ple_proj_norm_conv"])    # dW de los parametros entrenados enteros
    lora_ovh = 0.05 * fwd                                                       # ESTIMACION: matmuls LoRA fwd+bwd
    train = 3 * fwd + wgrad_full + lora_ovh                                     # fwd + recomputo + dgrad (+ wgrad solo en los entrenados)
    return {"active_matmul_params_B": active / 1e9, "fwd_gflop_tok": fwd / 1e9, "train_gflop_tok": train / 1e9}


SKUS = {  # tarifa: catalogo publico de Scaleway (EUR/min x 60, fr-par-2, leido el 2026-12-06 en b3_5): H100 0,047775 / L40S 0,024498 EUR/min.
    # Verificar en consola. Pico BF16 denso segun ficha NVIDIA. H100: 81.559 MiB medidos por nvidia-smi en la corrida de b3_5 (79,6 GiB).
    "L40S-1-48G": {"eur_h": 1.4699, "peak_tflops": 362, "usable_gib": 44.8, "tokens_micro": 2048},  # 4096 no cabe con margen del 8% (ver doc)
    "H100-1-80G": {"eur_h": 2.8665, "peak_tflops": 756, "usable_gib": 79.6, "tokens_micro": 16384},
}
TARGET_TOK_S = 8000.0   # objetivo real fijado por el usuario (Gate 0 lo informa; el suelo duro de aborto sigue en 2.000 tok/s)


def main() -> int:
    par = count_groups(read_shapes())
    lora = lora_params()
    total = sum(par.values())
    full = par["ple_table"] + par["ple_proj_norm_conv"] + par["routers"] + par["shared_expert_gate"] + par["hyper_connections"]
    print(f"{'grupo':28s} {'parametros':>16s}")
    for k, v in par.items():
        print(f"{k:28s} {v:16,d}")
    print(f"{'TOTAL (debe ser 9.00 B)':28s} {total:16,d}")
    print(f"\nentrenados enteros (tabla PLE + PLE proj/norm/conv + routers + HC): {full:,}  | LoRA: {sum(lora.values()):,}  {lora}")
    print(f"TOTAL entrenable: {full + sum(lora.values()):,} ({100 * (full + sum(lora.values())) / total:.1f}% de {total:,})")
    fl = flops_per_token(par, lora)
    print("\nFLOPs:", {k: round(v, 3) for k, v in fl.items()})
    res = {"params": par, "total_params": total, "full_trained_params": full, "lora_params": lora, "lora_total": sum(lora.values()),
           "ranks": {"attn": R_ATT, "deltanet": R_DN, "experts_per_expert": R_EXP, "shared": R_SH}, "flops": fl, "skus": {}}
    for sku, c in SKUS.items():
        m = memory(par, lora, c["tokens_micro"], 1024, c["usable_gib"])
        row = {"memory": m}
        for tag, mfu in (("mfu_8", 0.08), ("mfu_11", 0.11), ("mfu_20", 0.20)):
            tps = mfu * c["peak_tflops"] * 1e12 / (fl["train_gflop_tok"] * 1e9)
            row[tag] = {"mfu": mfu, "tok_s": round(tps), "eur_per_M_tokens": round(c["eur_h"] / 3600 / tps * 1e6, 3),
                        "eur_24M_tokens": round(24e6 / tps / 3600 * c["eur_h"], 2), "h_24M_tokens": round(24e6 / tps / 3600, 2)}
        row["mfu_needed_for_target"] = round(TARGET_TOK_S * fl["train_gflop_tok"] * 1e9 / (c["peak_tflops"] * 1e12), 3)
        row["mfu_needed_for_floor_2000"] = round(2000 * fl["train_gflop_tok"] * 1e9 / (c["peak_tflops"] * 1e12), 3)
        res["skus"][sku] = {**c, **row}
        mfu_line = f"   MFU necesario: 8.000 tok/s (objetivo) = {row['mfu_needed_for_target']:.1%} | 2.000 tok/s (suelo de aborto) = {row['mfu_needed_for_floor_2000']:.1%}"
        print(f"\n== {sku} (micro-batch {c['tokens_micro']} tok, {c['usable_gib']} GiB utiles, {c['eur_h']} EUR/h)")
        for k, v in m.items():
            print(f"   {k:26s} {v:8.2f}" if isinstance(v, float) else f"   {k:26s} {v}")
        for tag in ("mfu_8", "mfu_11", "mfu_20"):
            r = row[tag]
            print(f"   MFU {r['mfu']:.0%}: {r['tok_s']:>6,d} tok/s | {r['eur_per_M_tokens']:.3f} EUR/Mtok | 24 Mtok = {r['h_24M_tokens']:.2f} h = {r['eur_24M_tokens']:.2f} EUR")
        print(mfu_line)
    out = ROOT / "artifacts" / "healing_n1_budget.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\nescrito", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
