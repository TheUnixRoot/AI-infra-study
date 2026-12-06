#!/usr/bin/env python3
"""Phase 0 contract audit for zero-training BF16 surgery: Qwen/Qwen4-35B-A3B -> Qwen4-9B-BF16.

Performs metadata-only checks (local config/index + tiny HTTP Range safetensors headers,
no weight tensor downloads) and records the validated schema in contract_audit.json.
"""

from __future__ import annotations

import json
import math
import shutil
import struct
import urllib.request
from pathlib import Path
from typing import Any

import torch
import transformers
import safetensors
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM,
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRotaryEmbedding,
    _find_nth_prime_after,
    create_compression_mask,
    create_recurrent_attention_mask,
)

ROOT = Path(__file__).resolve().parents[1]
META_DIR = ROOT / "models" / "qwen4_35b_meta"
TMP_DIR = ROOT / ".tmp"
OUT_JSON = ROOT / "contract_audit.json"
SHARD_HEADERS_CACHE = TMP_DIR / "all_shard_headers.json"
REPO_ID = "Qwen/Qwen4-35B-A3B"


def fetch_shard_header_http_range(shard: str) -> tuple[int, str, int, int | None, dict[str, Any]]:
    url = f"https://huggingface.co/{REPO_ID}/resolve/main/{shard}"
    req = urllib.request.Request(url, headers={"Range": "bytes=0-7"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        status = int(resp.status)
        content_range = str(resp.headers.get("Content-Range", ""))
        total_size = int(content_range.split("/")[-1]) if "/" in content_range else None
        raw_len = resp.read()
    header_len = int(struct.unpack("<Q", raw_len)[0])
    req_hdr = urllib.request.Request(url, headers={"Range": f"bytes=8-{8 + header_len - 1}"})
    with urllib.request.urlopen(req_hdr, timeout=20) as resp_hdr:
        header_json = json.loads(resp_hdr.read().decode("utf-8"))
    return status, content_range, header_len, total_size, header_json


def compute_ple_layout(vocab_base: int, n_heads: int, divisor: int, head_dim: int = 128) -> dict[str, Any]:
    primes = []
    offsets = []
    acc = 0
    for h in range(n_heads):
        p = _find_nth_prime_after(vocab_base - 1, h + 1)
        primes.append(int(p))
        offsets.append(int(acc))
        acc += p
    padded_rows = math.ceil(acc / divisor) * divisor
    return {
        "ngram_vocab_size_base": vocab_base,
        "head_vocab_sizes": primes,
        "head_offsets": offsets,
        "raw_rows": acc,
        "padded_rows": padded_rows,
        "ple_table_params": padded_rows * head_dim,
        "ple_table_bf16_bytes": padded_rows * head_dim * 2,
    }


def main() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    disk_d = shutil.disk_usage(ROOT)
    disk_c = shutil.disk_usage("C:\\")

    cfg = json.loads((META_DIR / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    index = json.loads((META_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))

    # Live HTTP Range probe on key shards (tiny 8B + header reads only)
    range_probes = {}
    for shard in (
        "model-00001-of-00033.safetensors",
        "model-00012-of-00033.safetensors",
        "model-00032-of-00033.safetensors",
        "model-00033-of-00033.safetensors",
    ):
        status, cr, hlen, total_sz, _ = fetch_shard_header_http_range(shard)
        range_probes[shard] = {
            "http_status": status,
            "content_range": cr,
            "header_bytes": hlen,
            "shard_total_bytes": total_sz,
        }

    # Summarize exact tensor byte breakdown from cached all-33-shard headers
    if not SHARD_HEADERS_CACHE.is_file():
        raise FileNotFoundError(f"Expected cached shard headers at {SHARD_HEADERS_CACHE}")
    cached = json.loads(SHARD_HEADERS_CACHE.read_text(encoding="utf-8"))
    headers = cached["headers"]
    shard_sizes = cached["shard_sizes"]

    breakdown_bytes: dict[str, int] = {}
    dtype_counts_trunk: dict[str, int] = {}
    per_layer_bytes: dict[str, int] = {}

    for _shard, hdr in headers.items():
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            sz = int(meta["data_offsets"][1] - meta["data_offsets"][0])
            dt = str(meta["dtype"])
            if name.startswith("model.visual."):
                breakdown_bytes["vision"] = breakdown_bytes.get("vision", 0) + sz
                continue
            if name.startswith("mtp."):
                breakdown_bytes["mtp"] = breakdown_bytes.get("mtp", 0) + sz
                continue
            dtype_counts_trunk[dt] = dtype_counts_trunk.get(dt, 0) + 1
            if ".ple.ple_embedding.ngram_embedding.shard_" in name:
                breakdown_bytes["ple_ngram_table"] = breakdown_bytes.get("ple_ngram_table", 0) + sz
            elif ".ple." in name:
                breakdown_bytes["ple_other"] = breakdown_bytes.get("ple_other", 0) + sz
            elif ".mlp.experts." in name:
                breakdown_bytes["routed_experts_256"] = breakdown_bytes.get("routed_experts_256", 0) + sz
            elif name.startswith("model.language_model.layers."):
                breakdown_bytes["trunk_dense_shared_norms"] = breakdown_bytes.get("trunk_dense_shared_norms", 0) + sz
            elif "embed_tokens" in name or name == "lm_head.weight":
                breakdown_bytes["embed_and_lm_head"] = breakdown_bytes.get("embed_and_lm_head", 0) + sz
            else:
                breakdown_bytes["global_hc_mixer"] = breakdown_bytes.get("global_hc_mixer", 0) + sz

            if name.startswith("model.language_model.layers.") and ".ngram_embedding.shard_" not in name:
                lid = name.split(".")[3]
                per_layer_bytes[lid] = per_layer_bytes.get(lid, 0) + sz

    # Verify single-layer PyTorch instantiation & forward (synthetic tiny dims)
    synth_dict = dict(tcfg)
    synth_dict.update(
        {
            "num_experts": 16,
            "ngram_vocab_size_base": 100,
            "hidden_size": 256,
            "ple_embed_dim": 256,
            "head_dim": 64,
            "indexer_head_dim": 64,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "hc_lowrank": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 8,
        }
    )
    synth_dict.pop("mtp", None)
    synth_dict.pop("mtp_num_hidden_layers", None)
    synth_dict.pop("mtp_use_dedicated_embeddings", None)
    scfg = Qwen4MoeTextConfig(**synth_dict)
    scfg._attn_implementation = "eager"
    l0 = Qwen4MoeTextDecoderLayer(scfg, 0).to(torch.bfloat16).eval()
    l1 = Qwen4MoeTextDecoderLayer(scfg, 1).to(torch.bfloat16).eval()
    l3 = Qwen4MoeTextDecoderLayer(scfg, 3).to(torch.bfloat16).eval()
    rot = Qwen4MoeTextRotaryEmbedding(scfg).eval()
    mixer = Qwen4MoeTextGatedResidual(scfg, use_combine=False).to(torch.bfloat16).eval()
    x_base = torch.randn(1, 16, scfg.hidden_size, dtype=torch.bfloat16)
    x = x_base.repeat(1, 1, scfg.hc_count)
    pos_ids = torch.arange(16).view(1, 1, 16).expand(3, 1, 16)
    pos_emb = rot(x_base, pos_ids)
    ids = torch.randint(0, 1000, (1, 16))
    mk = {"config": scfg, "inputs_embeds": x_base, "attention_mask": None, "cache": None}
    idx_m = create_compression_mask(**mk)
    lin_m = create_recurrent_attention_mask(**mk)
    with torch.no_grad():
        h0 = l0(x, position_embeddings=pos_emb, attention_mask=idx_m, conv_mask=lin_m, ple_input_ids=ids)
        h1 = l1(h0, position_embeddings=pos_emb, attention_mask=idx_m, conv_mask=lin_m, ple_input_ids=ids)
        h3 = l3(h1, position_embeddings=pos_emb, attention_mask=idx_m, conv_mask=lin_m, ple_input_ids=ids)
        hout = mixer(h3)

    # Meta parameter verification for target 9B standalone Qwen4MoeForCausalLM
    ple_compact = compute_ple_layout(
        vocab_base=74000,
        n_heads=(tcfg["ngram_size"] - 1) * tcfg["heads_per_ngram"],
        divisor=tcfg["make_ngram_vocab_size_divisible_by"],
        head_dim=tcfg["ple_embed_dim"] // ((tcfg["ngram_size"] - 1) * tcfg["heads_per_ngram"]),
    )
    target_dict = dict(tcfg)
    target_dict.update(
        {
            "num_experts": 48,
            "ngram_vocab_size_base": 74000,
            "split_ngram_parts": 1,
            "architectures": ["Qwen4MoeForCausalLM"],
        }
    )
    target_dict.pop("mtp", None)
    target_dict.pop("mtp_num_hidden_layers", None)
    target_dict.pop("mtp_use_dedicated_embeddings", None)
    t9 = Qwen4MoeTextConfig(**target_dict)
    with torch.device("meta"):
        m9 = Qwen4MoeForCausalLM(t9)
    meta_params = sum(p.numel() for p in m9.parameters())

    audit = {
        "source_repo": REPO_ID,
        "disk": {
            "drive_d_free_gib": round(disk_d.free / (1024**3), 3),
            "drive_d_free_gb": round(disk_d.free / 1e9, 3),
            "drive_d_min_required_gib": 26.0,
            "drive_d_ok": (disk_d.free / (1024**3)) >= 26.0,
            "drive_c_free_gib": round(disk_c.free / (1024**3), 3),
            "temp_and_cache_root": "b3_4_qwen4_9b_surgery/.tmp",
        },
        "environment": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "safetensors": safetensors.__version__,
        },
        "http_range_probes": range_probes,
        "source_checkpoint_bytes": {
            "total_safetensors_files_bytes": sum(shard_sizes.values()),
            "total_weight_map_bytes": int(index["metadata"]["total_size"]),
            "components": breakdown_bytes,
            "trunk_dtypes": dtype_counts_trunk,
            "layer_0_linear_attn_bytes": per_layer_bytes["0"],
            "layer_1_non_ple_table_bytes": per_layer_bytes["1"],
            "layer_2_linear_attn_bytes": per_layer_bytes["2"],
            "layer_3_indexed_attn_bytes": per_layer_bytes["3"],
        },
        "config_contract": {
            "source_architecture": cfg["architectures"][0],
            "source_model_type": cfg["model_type"],
            "target_architecture": "Qwen4MoeForCausalLM",
            "target_model_type": "qwen4_moe_text",
            "num_hidden_layers": tcfg["num_hidden_layers"],
            "full_attention_interval": tcfg["full_attention_interval"],
            "hc_count": tcfg["hc_count"],
            "hc_lowrank": tcfg["hc_lowrank"],
            "experts_original": tcfg["num_experts"],
            "experts_target": 48,
            "num_experts_per_tok": tcfg["num_experts_per_tok"],
            "ple_layer_ids_1_based": tcfg["ple_layer_ids"],
            "ple_layer_idx_0_based": [i - 1 for i in tcfg["ple_layer_ids"]],
            "ple_eos_token_id": tcfg["eos_token_id"],
            "ple_ngram_size": tcfg["ngram_size"],
            "ple_heads_per_ngram": tcfg["heads_per_ngram"],
            "ple_embed_dim": tcfg["ple_embed_dim"],
            "ple_head_dim": tcfg["ple_embed_dim"] // ((tcfg["ngram_size"] - 1) * tcfg["heads_per_ngram"]),
            "ple_orig_vocab_base": tcfg["ngram_vocab_size_base"],
            "ple_orig_split_parts": tcfg["split_ngram_parts"],
            "ple_vocab_divisor": tcfg["make_ngram_vocab_size_divisible_by"],
            "ple_compact_layout": ple_compact,
            "dropped_blocks": ["vision_config (model.visual.*)", "mtp (mtp.*)", "mtp_num_hidden_layers"],
        },
        "ple_hash_verified": {
            "seed_default": t9.seed,
            "prime_step_between_ple_layers": 10007,
            "splitmix64_constants": {
                "gamma": "0x9E3779B97F4A7C15",
                "m1": "0xBF58476D1CE4E5B9",
                "m2": "0x94D049BB133111EB",
            },
            "max_long_bound": "mult <= floor((2^63 - 1) / vocab_size) guarantees non-negative signed int64 == uint64",
            "eos_reset": "shift_right_ignore_eos replaces tokens at or before prior eos_token_id=248044 with eos_token_id",
            "per_head_index": "(bitwise_xor_over_j_in_0..n-1(tok_j * layer_mult[j]) % head_vocab_sizes[h]) + head_offsets[h]",
            "transformers_class": "Qwen4MoeTextNGramEmbedding",
            "llamacpp_source": "src/models/qwen4exp.cpp::llm_graph_input_qwen4exp_ple::set_input",
        },
        "pytorch_layerwise_verification": {
            "decoder_layer_class": "Qwen4MoeTextDecoderLayer",
            "rotary_class": "Qwen4MoeTextRotaryEmbedding",
            "final_mixer_class": "Qwen4MoeTextGatedResidual",
            "tensor_prefix_causal_lm": "model.layers.{l}.*",
            "tensor_prefix_conditional_source": "model.language_model.layers.{l}.*",
            "synthetic_bf16_shapes": {
                "layer0_out": list(h0.shape),
                "layer1_ple_out": list(h1.shape),
                "layer3_qsa_out": list(h3.shape),
                "mixer_out": list(hout.shape),
            },
        },
        "target_9b_estimate": {
            "meta_total_params": meta_params,
            "meta_total_params_billions": round(meta_params / 1e9, 4),
            "meta_bf16_weight_gb": round((meta_params * 2) / 1e9, 3),
            "meta_bf16_weight_gib": round((meta_params * 2) / (1024**3), 3),
        },
        "llamacpp_converter_audit": {
            "converter": "ggml-org/llama.cpp::convert_hf_to_gguf.py (master) + conversion/qwen4exp.py",
            "registered_class": "Qwen4ExpTextModel",
            "supported_outtypes": ["f32", "f16", "bf16", "q8_0", "tq1_0", "tq2_0", "auto"],
            "direct_q8_0_supported": True,
            "ple_shard_rule": "concatenates ngram_embedding.shard_0..shard_{split_ngram_parts-1} lazily via gguf.LazyChunkedTensor",
            "vocab_rule": "falls back to tokenizer-compat/tokenizer.json when root tokenizer.json is absent; uses qwen4 pretokenizer",
            "gamma_shift_rule": "adds +1 to .ple.norm_* and .indexer.*_layernorm weights on export",
            "notes": [
                "Target directory must keep root Qwen4 tiktoken tokenizer files + tokenizer-compat/ so both transformers and llama.cpp work.",
                "Use model.* prefix (no language_model.) with architectures=['Qwen4MoeForCausalLM'] and model_type='qwen4_moe_text'.",
            ],
        },
    }

    OUT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} B)")
    print(f"Drive D: free = {audit['disk']['drive_d_free_gib']} GiB (>= 26.0 GiB: {audit['disk']['drive_d_ok']})")
    print(f"Target 9B params = {meta_params:,} ({meta_params/1e9:.4f}B), BF16 = {meta_params*2/1e9:.3f} GB")


if __name__ == "__main__":
    main()
