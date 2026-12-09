#!/usr/bin/env python3
"""FASE 0 (0 EUR, sin descargar pesos) · anatomia exacta de google/gemma-4-26B-A4B-it y tamano de los cortes de expertos.

    python phase0_anatomy.py            # escribe anatomy_26b_a4b.json (se regenera siempre del Hub; nada se cachea salvo ~40 MiB de cabeceras GGUF en D:)

Fuentes (todas del Hub, solo lectura):
  * config.json del repo (hiperparametros);
  * cabeceras de los 2 shards safetensors por HTTP Range (HfApi.get_safetensors_metadata): nombre, forma y dtype de CADA tensor;
  * cabeceras (tabla de tensores) de GGUF de referencia por HTTP Range (los primeros 40 MiB): tipo de cuantizacion REAL de cada tensor en Q4_K_M / Q3_K_M, de modo que el
    tamano de un corte se calcula tensor a tensor (los tensores con una dimension de 128 expertos se escalan K/128), no por una proporcion global.
Cada cifra derivada se marca como `measured` (leida de una cabecera) o `derived` (calculo). Nada de esto sustituye a medir el modelo podado real.
"""
from __future__ import annotations

import json
import math
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT / "b3_1_hadamard_bonsai"))
from make_bonsai_ablation import read_gguf_header  # noqa: E402

MODEL = "google/gemma-4-26B-A4B-it"
GGUF_REFS = {                                                    # GGUF estandar de llama-quantize (no "dynamic"): mezcla Q4_K/Q6_K representativa de `Q4_K_M`
    "Q4_K_M": ("bartowski/google_gemma-4-26B-A4B-it-GGUF", "google_gemma-4-26B-A4B-it-Q4_K_M.gguf"),
    "Q3_K_M": ("bartowski/google_gemma-4-26B-A4B-it-GGUF", "google_gemma-4-26B-A4B-it-Q3_K_M.gguf"),
}
CUTS = (128, 64, 48, 40, 37, 32, 24)                                     # 128 = sin podar (control); 64 = 50 %, 48 = 37,5 %, 32 = 25 %
# bytes por elemento de cada tipo GGML (id del tipo -> (nombre, bytes por bloque, elementos por bloque))
GGML = {0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32), 6: ("Q5_0", 22, 32), 7: ("Q5_1", 24, 32), 8: ("Q8_0", 34, 32), 10: ("Q2_K", 84, 256),
        11: ("Q3_K", 110, 256), 12: ("Q4_K", 144, 256), 13: ("Q5_K", 176, 256), 14: ("Q6_K", 210, 256), 30: ("BF16", 2, 1)}
GiB = 2 ** 30


def tmp_dir() -> Path:
    p = Path(os.environ.get("TMP") or str(REPO_ROOT / ".tmp"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def fetch_head(repo: str, fname: str, nbytes: int, dest: Path) -> int:
    """Primeros `nbytes` del fichero por HTTP Range; devuelve el tamano total del fichero."""
    from huggingface_hub import hf_hub_url
    url = hf_hub_url(repo, fname)
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        total = int(r.headers.get("Content-Range", "bytes 0-0/0").rsplit("/", 1)[-1])
        dest.write_bytes(r.read())
    return total


def tensor_bytes(t: dict, n_exp: int, cut: int) -> float:
    ne = math.prod(t["dims"])
    name, bpb, epb = GGML[t["type"]]
    b = ne * bpb / epb
    # tensores que llevan la dimension de expertos: ffn_*_exps (3D), ffn_gate_inp.weight [n_embd, n_expert] y los escalares por experto (`*_exps.scale`, `ffn_gate_inp`)
    per_expert = "_exps" in t["name"] or t["name"].endswith("ffn_gate_inp.weight") or (n_exp in t["dims"] and len(t["dims"]) == 1)
    return b * cut / n_exp if per_expert else b


def gguf_cuts(repo: str, fname: str, n_exp: int) -> dict:
    d = tmp_dir() / f"head_{fname}.bin"
    total = fetch_head(repo, fname, 40 * 2 ** 20, d)
    h = read_gguf_header(d)
    d.unlink()
    ts = h["tensors"]
    kv = {k: v for k, _, v in h["kv"] if not isinstance(v, (list, tuple, bytes))}
    unk = sorted({t["type"] for t in ts if t["type"] not in GGML})
    if unk:
        raise SystemExit(f"tipos GGML sin tabla de tamano: {unk}")
    by_type: dict[str, float] = {}
    for t in ts:
        by_type[GGML[t["type"]][0]] = by_type.get(GGML[t["type"]][0], 0.0) + tensor_bytes(t, n_exp, n_exp)
    full = sum(tensor_bytes(t, n_exp, n_exp) for t in ts)
    out = {"repo": repo, "file": fname, "file_bytes": total, "n_tensors": len(ts), "tensor_data_bytes_from_header": int(full),
           "header_vs_file_gap_mib": round((total - full) / 2 ** 20, 1), "bytes_by_type_gib": {k: round(v / GiB, 3) for k, v in sorted(by_type.items())},
           "expert_count_kv": next((v for k, v in kv.items() if k.endswith("expert_count")), None), "cuts_gib": {}}
    for c in CUTS:
        out["cuts_gib"][str(c)] = round(sum(tensor_bytes(t, n_exp, c) for t in ts) / GiB, 2)
    return out


def main() -> int:
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    cfg_path = hf_hub_download(MODEL, "config.json", cache_dir=str(tmp_dir() / "hf_cfg"))
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    meta = api.get_safetensors_metadata(MODEL)
    shapes = {}
    for sf in meta.files_metadata.values():
        for name, ti in sf.tensors.items():
            shapes[name] = (ti.dtype, list(ti.shape))
    E, TOPK, L = tc["num_experts"], tc["top_k_experts"], tc["num_hidden_layers"]
    groups: dict[str, int] = {}
    vis = aud = 0
    for name, (dt, shp) in shapes.items():
        n = math.prod(shp)
        if name.startswith("model.vision_tower") or name.startswith("model.embed_vision"):
            vis += n
            continue
        if "audio" in name:
            aud += n
            continue
        g = ("experts" if ".experts." in name else "router" if ".router." in name else "dense_mlp" if ".mlp." in name else
             "attention" if ".self_attn." in name and "norm" not in name else "embedding" if "embed_tokens" in name else "norms_scalars")
        groups[g] = groups.get(g, 0) + n
    text = sum(groups.values())
    per_idx = sum(math.prod(s) // E for n, (d, s) in shapes.items() if ".experts." in n)
    non_exp = text - groups["experts"]
    expert_names = sorted({n.split(f"layers.{i}.")[-1] for n in shapes for i in (0,) if f"layers.{i}." in n and (".experts." in n or ".router." in n)})
    tables = {"BF16": {}}
    for c in CUTS:
        tp = non_exp + per_idx * c
        tables["BF16"][str(c)] = {"text_params_B": round(tp / 1e9, 2), "gib": round(tp * 2 / GiB, 2), "active_params_B_top%d" % TOPK: round((non_exp + per_idx * TOPK) / 1e9, 2)}
    refs = {k: gguf_cuts(r, f, E) for k, (r, f) in GGUF_REFS.items()}
    anatomy = {
        "model": MODEL, "kind": "anatomy from config.json + safetensors headers (HTTP Range) + GGUF headers; NO weights downloaded",
        "hub_sha": api.model_info(MODEL).sha,
        "config": {"architectures": cfg["architectures"], "layers": L, "num_experts": E, "top_k_experts": TOPK, "hidden_size": tc["hidden_size"],
                   "moe_intermediate_size": tc["moe_intermediate_size"], "dense_intermediate_size": tc["intermediate_size"], "enable_moe_block": tc.get("enable_moe_block"),
                   "num_attention_heads": tc["num_attention_heads"], "num_key_value_heads": tc["num_key_value_heads"], "num_global_key_value_heads": tc.get("num_global_key_value_heads"),
                   "head_dim": tc["head_dim"], "global_head_dim": tc.get("global_head_dim"), "attention_k_eq_v": tc.get("attention_k_eq_v"), "sliding_window": tc.get("sliding_window"),
                   "layer_pattern": f"{tc['layer_types'].count('sliding_attention')} sliding + {tc['layer_types'].count('full_attention')} full", "vocab_size": tc["vocab_size"],
                   "tie_word_embeddings": cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings")), "hidden_size_per_layer_input": tc.get("hidden_size_per_layer_input"),
                   "num_kv_shared_layers": tc.get("num_kv_shared_layers"), "final_logit_softcapping": tc.get("final_logit_softcapping"),
                   "has_ple": bool(tc.get("hidden_size_per_layer_input")), "audio_config": cfg.get("audio_config"), "max_position_embeddings": tc.get("max_position_embeddings")},
        "tensors_total": len(shapes), "params_B": {k: round(v / 1e9, 3) for k, v in groups.items()} | {"text_total": round(text / 1e9, 3), "vision_tower_and_embed_vision": round(vis / 1e9, 3),
                                                                                                         "audio": round(aud / 1e9, 3)},
        "params_per_expert_index_all_layers_M": round(per_idx / 1e6, 1), "per_layer_expert_and_router_tensors": expert_names,
        "vision_tower_bf16_gib": round(vis * 2 / GiB, 2), "bf16_tables": tables,
        "gguf_reference_files": refs,
        "notes": ["`bf16_tables`: derived = parametros de texto x 2 bytes (sin vision_tower, que se separa en la version text-only)",
                  "`gguf_reference_files[*].cuts_gib`: derived = suma tensor a tensor del GGUF de referencia con los tensores de expertos escalados K/128; `header_vs_file_gap_mib` mide cuanto se separa la suma de la cabecera del fichero real",
                  "Los cortes son una cota del TAMANO; la calidad del modelo podado no se conoce hasta medirlo (ver PRUNING_BLUEPRINT.md)"],
    }
    (HERE / "anatomy_26b_a4b.json").write_text(json.dumps(anatomy, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"params_B": anatomy["params_B"], "bf16": tables["BF16"], "Q4_K_M_cuts": refs["Q4_K_M"]["cuts_gib"], "Q3_K_M_cuts": refs["Q3_K_M"]["cuts_gib"],
                      "ref_file_gib": {k: round(v["file_bytes"] / GiB, 2) for k, v in refs.items()}, "header_gap_mib": {k: v["header_vs_file_gap_mib"] for k, v in refs.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
