"""Modelo Qwen4-MoE diminuto (~0,5 M parametros) con el MISMO formato en disco que out/Qwen4-9B-v2-BF16 (expertos fusionados,
`ngram_embedding.shard_0.weight`, indice safetensors) + datos de juguete. Sirve para probar en CPU todo el camino del healing
(carga, LoRA, entrenamiento, checkpoints, fusion) sin GPU ni pesos reales."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

# Configuracion de v2 (config.json) con las dimensiones reducidas. Se conservan las capas: 3 DeltaNet + 1 atencion completa, PLE en la capa 1.
BASE = {
    "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 1, "eos_token_id": 1, "dtype": "bfloat16",
    "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 16, "head_dim": 32, "heads_per_ngram": 8, "hidden_act": "silu",
    "hidden_size": 64, "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 16, "indexer_kv_heads": 1,
    "indexer_n_heads": 2, "initializer_range": 0.02, "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_value_head_dim": 16,
    "make_ngram_vocab_size_divisible_by": 512, "mamba_ssm_dtype": "float32", "max_position_embeddings": 512, "moe_intermediate_size": 32,
    "ngram_size": 3, "ngram_vocab_size_base": 300, "num_attention_heads": 4, "num_experts": 8, "num_experts_per_tok": 2,
    "num_hidden_layers": 4, "num_key_value_heads": 2, "output_gate_type": "sigmoid", "output_router_logits": False,
    "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": 64, "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.25, "rope_theta": 10000, "rope_type": "default"},
    "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": 32, "split_ngram_parts": 1, "tie_word_embeddings": False,
    "use_cache": False, "vocab_size": 512,
}
EOS = 1
VOCAB = 512


def tiny_config():
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    cfg = Qwen4MoeTextConfig(**BASE)
    cfg._attn_implementation = "sdpa"
    return cfg


def build_tiny_model(dtype=torch.float32, seed: int = 0):
    """Modelo diminuto en memoria con normas/puertas aleatorias para que todas las rutas importen."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
    torch.manual_seed(seed)
    m = Qwen4MoeForCausalLM(tiny_config()).to(dtype)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.ndim == 1:
                p.normal_(0.0, 0.1)
            elif "experts" in n or "ngram_embedding" in n or "gate.weight" in n:
                p.normal_(0.0, 0.05)
    return m


def build_tiny_checkpoint(dst: Path, dtype=torch.float32, seed: int = 0) -> Path:
    """Escribe `dst` con el layout de v2: model.safetensors + index + config.json (+ v2_provenance.json)."""
    from safetensors.torch import save_file
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    m = build_tiny_model(dtype, seed)
    sd = {k.replace("ngram_embedding.weight", "ngram_embedding.shard_0.weight"): v.contiguous().clone() for k, v in m.state_dict().items()}
    save_file(sd, str(dst / "model-00001-of-00001.safetensors"), metadata={"format": "pt"})
    (dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": sum(v.numel() * v.element_size() for v in sd.values())},
         "weight_map": {k: "model-00001-of-00001.safetensors" for k in sd}}), encoding="utf-8")
    m.config.save_pretrained(str(dst))
    (dst / "v2_provenance.json").write_text(json.dumps({"tiny": True}), encoding="utf-8")
    return dst


def build_tiny_data(dst: Path, rows: int = 24, row_len: int = 64, heldout_len: int = 32, seed: int = 0) -> Path:
    """data_heal de juguete: filas aleatorias con EOS, 16 chunks held-out y reference.json (sin cifras reales)."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tr = rng.integers(2, VOCAB, (rows, row_len)).astype(np.uint32)
    tr[:, ::17] = EOS
    ho = rng.integers(2, VOCAB, (16, heldout_len)).astype(np.int32)
    np.save(dst / "train_ids.npy", tr)
    np.save(dst / "heldout_ids.npy", ho)
    (dst / "heldout_meta.json").write_text(json.dumps({"domains": ["en", "en", "es", "es", "code", "code", "think", "think"] + ["en_extra"] * 8, "seq": heldout_len}), encoding="utf-8")
    (dst / "train_meta.json").write_text(json.dumps({"rows": rows, "row_len": row_len, "tiny": True, "verification": {"pass": True}}), encoding="utf-8")
    (dst / "reference.json").write_text(json.dumps({"tiny": True}), encoding="utf-8")
    return dst
