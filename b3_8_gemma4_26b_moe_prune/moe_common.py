"""Utilidades comunes de la Fase 1 (poda + healing de Gemma 4 26B-A4B): nombres de tensor del checkpoint real y carga del modelo de TEXTO en `transformers`. 0 EUR.

Layout real (cabecera de safetensors de google/gemma-4-26B-A4B-it): `model.language_model.layers.N.{experts.gate_up_proj [E,2I,H], experts.down_proj [E,H,I],
router.proj.weight [E,H], router.per_expert_scale [E], router.scale [H], ...}`, `model.language_model.embed_tokens.weight`, `model.vision_tower.*`, `model.embed_vision.*`.
`Gemma4ForCausalLM` (solo texto) espera los mismos nombres sin `language_model.`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch

LANG = "model.language_model."
NON_TEXT = ("model.vision_tower", "model.embed_vision", "model.audio_tower", "model.embed_audio")
EXPERT_RX = re.compile(r"^(?P<pre>.*\.layers\.(?P<layer>\d+)\.)(?P<what>experts\.gate_up_proj|experts\.down_proj|router\.proj\.weight|router\.per_expert_scale)$")
AUX_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json", "generation_config.json")


def is_non_text(name: str) -> bool:
    return name.startswith(NON_TEXT)


def to_text_name(name: str) -> str | None:
    """Nombre del checkpoint real -> nombre en `Gemma4ForCausalLM`; None si el tensor no es de texto."""
    if is_non_text(name):
        return None
    if name.startswith(LANG):
        return "model." + name[len(LANG):]
    return name


def read_config(ckpt: Path) -> tuple[dict, dict]:
    """(config completo, text_config); acepta tanto el layout multimodal (`text_config`) como el de solo texto (plano)."""
    cfg = json.loads((Path(ckpt) / "config.json").read_text(encoding="utf-8"))
    return cfg, cfg.get("text_config", cfg)


def shard_files(ckpt: Path) -> list[Path]:
    return sorted(Path(ckpt).glob("*.safetensors"))


def load_text_causal_lm(ckpt: Path, dtype: torch.dtype = torch.bfloat16, device: str = "cpu"):
    """Instancia `Gemma4ForCausalLM` con el text_config del checkpoint y carga los tensores de texto (un tensor cada vez, directo al dispositivo).
    Falla si falta algun tensor de texto o sobra alguno inesperado (solo se permite `lm_head.weight`, atado al embedding)."""
    from safetensors import safe_open
    from transformers.models.gemma4 import modeling_gemma4 as M
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    _, tc = read_config(ckpt)
    cfg = Gemma4TextConfig.from_dict(dict(tc))
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            model = M.Gemma4ForCausalLM(cfg)
    finally:
        torch.set_default_dtype(prev)
    own = set(model.state_dict().keys())
    seen = set()
    sd = model.state_dict()
    with torch.no_grad():
        for shard in shard_files(ckpt):
            with safe_open(str(shard), framework="pt") as f:
                for k in f.keys():
                    nm = to_text_name(k)
                    if nm is None:
                        continue
                    if nm not in sd:
                        raise KeyError(f"tensor del checkpoint sin destino en Gemma4ForCausalLM: {k} -> {nm}")
                    t = f.get_tensor(k)
                    if tuple(t.shape) != tuple(sd[nm].shape):
                        raise ValueError(f"{k}: forma {tuple(t.shape)} != {tuple(sd[nm].shape)} (config num_experts={cfg.num_experts})")
                    sd[nm].copy_(t.to(device=sd[nm].device, dtype=sd[nm].dtype))
                    seen.add(nm)
    missing = sorted(own - seen - {"lm_head.weight"})
    if missing:
        raise KeyError(f"faltan {len(missing)} tensores de texto en el checkpoint: {missing[:4]}")
    model.tie_weights()
    model.eval()
    return model
