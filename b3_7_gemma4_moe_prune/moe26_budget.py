#!/usr/bin/env python3
"""Presupuesto exacto de parametros de google/gemma-4-26B-A4B a partir de las cabeceras reales de safetensors (sin descargar pesos).

Fuentes congeladas en esta carpeta: gemma4_26b_a4b_config.json (config.json del repo) y gemma4_26b_a4b_tensor_shapes.json
(HfApi.get_safetensors_metadata). Imprime parametros por grupo y el tamano del modelo de TEXTO para cada corte de expertos."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
shapes = json.loads((HERE / "gemma4_26b_a4b_tensor_shapes.json").read_text(encoding="utf-8"))
cfg = json.loads((HERE / "gemma4_26b_a4b_config.json").read_text(encoding="utf-8"))["text_config"]
E, TOPK, L = cfg["num_experts"], cfg["top_k_experts"], cfg["num_hidden_layers"]
groups: dict[str, int] = {}
for name, (dtype, shape) in shapes.items():
    n = math.prod(shape)
    if name.startswith("model.vision_tower") or name.startswith("model.embed_vision"):
        g = "vision (fuera del GGUF de texto)"
    elif ".experts." in name:
        g = "expertos (fusionados 3D)"
    elif ".router." in name:
        g = "router"
    elif ".mlp." in name:
        g = "MLP denso (paralelo al MoE)"
    elif ".self_attn." in name and "norm" not in name:
        g = "atencion (proyecciones)"
    elif "embed_tokens" in name:
        g = "embedding (tied)"
    else:
        g = "normas y escalares"
    groups[g] = groups.get(g, 0) + n
text = {k: v for k, v in groups.items() if not k.startswith("vision")}
per_expert_layers = sum(math.prod(s) // E for n, (d, s) in shapes.items() if ".experts." in n)   # parametros de UN indice de experto en las 30 capas
print(f"capas={L} expertos={E} top_k={TOPK} hidden={cfg['hidden_size']} moe_inter={cfg['moe_intermediate_size']} dense_inter={cfg['intermediate_size']}")
for k, v in groups.items():
    print(f"  {k:36s} {v / 1e9:8.3f} B")
non_exp = sum(v for k, v in text.items() if not k.startswith("expertos"))
print(f"  un indice de experto en las {L} capas: {per_expert_layers / 1e6:.1f} M params")
print(f"  texto total {sum(text.values()) / 1e9:.2f} B | activos por token (top-{TOPK}) {(non_exp + per_expert_layers * TOPK) / 1e9:.2f} B")
print("\ncorte -> texto (B params) | BF16 (GiB) | PQ2_0 aprox. (GiB, expertos+MLP+atencion a 2,125 bpw, embedding a Q6_K 6,56 bpw)")
emb = groups["embedding (tied)"]
for n in (16, 24, 32, 40, 48, 64):
    total = non_exp + per_expert_layers * n
    tern = total - emb
    gib_pq = (tern * 2.125 + emb * 6.5625) / 8 / 2**30
    print(f"  {n:3d} expertos -> {total / 1e9:6.2f} B | {total * 2 / 2**30:6.2f} | {gib_pq:6.2f}")
