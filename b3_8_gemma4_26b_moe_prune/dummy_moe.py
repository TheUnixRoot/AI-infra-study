#!/usr/bin/env python3
"""Modelo DUMMY de Gemma 4 MoE (2 capas, 16 expertos, top_k 4) en el LAYOUT REAL del checkpoint de google/gemma-4-26B-A4B-it (0 EUR, CPU, segundos).

    python dummy_moe.py --out DIR [--experts 16] [--seed 0]

Escribe en DIR un checkpoint safetensors con los nombres de tensor del repo real (`model.language_model.layers.N.experts.gate_up_proj`, `...router.proj.weight`,
`model.vision_tower.*`, `model.embed_vision.*`), un `config.json` con la estructura del real (`Gemma4ForConditionalGeneration` + `text_config` + `vision_config`) y los
ficheros del tokenizador de Gemma 4 si se le pasa `--tokenizer-dir` (necesarios solo para el test de conversion a GGUF). Vocabulario 262.144 como el real.
Los pesos son aleatorios: sirve para probar tuberia, formas y semantica, NO calidad.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REAL_CONFIG = HERE.parent / "b3_7_gemma4_moe_prune" / "gemma4_26b_a4b_config.json"          # config.json congelado del repo real
AUX = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json", "generation_config.json")


def tiny_text_config(experts: int = 16, top_k: int = 4, vocab: int = 262144) -> dict:
    real = json.loads(REAL_CONFIG.read_text(encoding="utf-8"))["text_config"]
    tc = dict(real)
    tc.update(vocab_size=vocab, hidden_size=64, intermediate_size=96, moe_intermediate_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
              num_global_key_value_heads=1, head_dim=16, global_head_dim=32, num_experts=experts, top_k_experts=top_k, layer_types=["sliding_attention", "full_attention"],
              sliding_window=16, max_position_embeddings=2048, hidden_size_per_layer_input=0, num_kv_shared_layers=0)
    return tc


def build(out: Path, experts: int = 16, top_k: int = 4, seed: int = 0, tokenizer_dir: Path | None = None, vocab: int = 262144) -> dict:
    from safetensors.torch import save_file
    from transformers.models.gemma4 import modeling_gemma4 as M
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    out.mkdir(parents=True, exist_ok=True)
    tc = tiny_text_config(experts, top_k, vocab)
    torch.manual_seed(seed)
    cfg = Gemma4TextConfig.from_dict(tc)
    model = M.Gemma4ForCausalLM(cfg).to(torch.bfloat16)
    with torch.no_grad():                                          # que el router/escala por experto no sean triviales (los valores por defecto hacen la poda indistinguible)
        for layer in model.model.layers:
            layer.router.per_expert_scale.copy_(0.5 + torch.rand(experts))
            layer.router.proj.weight.mul_(8.0)
        model.model.embed_tokens.weight.mul_(12.0)               # logits con picos (tied lm_head): con logits planos la cola de 262k tokens domina y la KD no se mide
    tensors = {}
    for k, v in model.state_dict().items():
        if k == "lm_head.weight":                                  # atado al embedding (tie_word_embeddings)
            continue
        tensors["model.language_model." + k[len("model."):] if k.startswith("model.") else k] = v.detach().clone().contiguous()
    g = torch.Generator().manual_seed(seed + 1)
    tensors["model.vision_tower.encoder.dummy.weight"] = torch.randn(32, 16, generator=g).to(torch.bfloat16)
    tensors["model.embed_vision.embedding_projection.weight"] = torch.randn(64, 32, generator=g).to(torch.bfloat16)
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    real = json.loads(REAL_CONFIG.read_text(encoding="utf-8"))
    real["text_config"] = tc
    (out / "config.json").write_text(json.dumps(real, indent=1) + "\n", encoding="utf-8", newline="\n")
    if tokenizer_dir:
        for n in AUX:
            if (tokenizer_dir / n).exists():
                shutil.copy2(tokenizer_dir / n, out / n)
    return {"dir": str(out), "tensors": len(tensors), "experts": experts, "top_k": top_k}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    a = ap.parse_args()
    print(json.dumps(build(a.out, a.experts, a.top_k, a.seed, a.tokenizer_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
