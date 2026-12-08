#!/usr/bin/env python3
"""Modelo Gemma 4 sintetico minusculo (GGUF) para el Gate 0 del entrenador de Fase B y para los tests. Misma topologia que el E2B real en lo que importa:
SWA + global, KV compartido (capas 4-5 leen de 2-3), `k_eq_v` en una capa global donante, PLE, softcap, layer_output_scale. Pesos aleatorios: no mide calidad."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import gguf

V, E, L, NH, NKV, HD_S, HD_G, FF, NPLE, WIN = 512, 512, 6, 4, 1, 128, 256, 1024, 64, 16
IS_SWA = [1, 1, 1, 0, 1, 0]          # donantes: capa 2 (SWA) y capa 3 (global); capas 4 (SWA) y 5 (global) comparten KV (n_kv_shared = 2)
NSHARED = 2


def make_tiny_gguf(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(str(path), "gemma4")
    w.add_uint32("gemma4.block_count", L)
    w.add_uint32("gemma4.embedding_length", E)
    w.add_uint32("gemma4.attention.head_count", NH)
    w.add_uint32("gemma4.attention.head_count_kv", NKV)
    w.add_uint32("gemma4.feed_forward_length", FF)
    w.add_array("gemma4.attention.sliding_window_pattern", [bool(x) for x in IS_SWA])
    w.add_float32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_uint32("gemma4.attention.sliding_window", WIN)
    w.add_float32("gemma4.final_logit_softcapping", 30.0)
    w.add_uint32("gemma4.attention.key_length", HD_G)
    w.add_uint32("gemma4.attention.key_length_swa", HD_S)
    w.add_float32("gemma4.rope.freq_base", 1e6)
    w.add_float32("gemma4.rope.freq_base_swa", 1e4)
    w.add_uint32("gemma4.embedding_length_per_layer_input", NPLE)
    w.add_uint32("gemma4.attention.shared_kv_layers", NSHARED)

    def lin(out_f, in_f):
        return (rng.standard_normal((out_f, in_f)) / np.sqrt(in_f)).astype(np.float16)

    def norm(n):
        return (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    add = w.add_tensor
    add("token_embd.weight", lin(V, E))
    add("per_layer_token_embd.weight", lin(V, L * NPLE))
    add("per_layer_model_proj.weight", lin(L * NPLE, E))
    add("per_layer_proj_norm.weight", norm(NPLE))
    add("output_norm.weight", norm(E))
    add("rope_freqs.weight", np.linspace(1.0, 2.0, HD_G // 2).astype(np.float32))
    for il in range(L):
        hd = HD_S if IS_SWA[il] else HD_G
        p = f"blk.{il}."
        owns_kv = il < L - NSHARED
        add(p + "attn_norm.weight", norm(E))
        add(p + "attn_q.weight", lin(NH * hd, E))
        add(p + "attn_q_norm.weight", norm(hd))
        if owns_kv:
            add(p + "attn_k.weight", lin(NKV * hd, E))
            add(p + "attn_k_norm.weight", norm(hd))
            if il != 3:                      # la capa 3 (global, donante) no tiene attn_v: V = K cruda (`k_eq_v`)
                add(p + "attn_v.weight", lin(NKV * hd, E))
        add(p + "attn_output.weight", lin(E, NH * hd))
        add(p + "post_attention_norm.weight", norm(E))
        add(p + "ffn_norm.weight", norm(E))
        add(p + "ffn_gate.weight", lin(FF, E))
        add(p + "ffn_up.weight", lin(FF, E))
        add(p + "ffn_down.weight", lin(E, FF))
        add(p + "post_ffw_norm.weight", norm(E))
        add(p + "inp_gate.weight", lin(NPLE, E))
        add(p + "proj.weight", lin(E, NPLE))
        add(p + "post_norm.weight", norm(E))
        add(p + "layer_output_scale.weight", np.array([0.9], dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
