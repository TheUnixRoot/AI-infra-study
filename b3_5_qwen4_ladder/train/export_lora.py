#!/usr/bin/env python3
"""Exportacion dual de LoRA Paso 2 (PEFT oficial + GGUF) y comprobacion de paridad frente al modelo fusionado.

Convierte el estado de `heal_lib`/`lora_train.py` (`lora_state_*.safetensors`) a:
  1. Formato PEFT oficial para vLLM (`base_model.model.model.language_model.layers.N...` y expertos por separado
     `mlp.experts.{e}.{gate_proj,up_proj,down_proj}.lora_{A,B}.weight`).
  2. GGUF (`convert_lora_to_gguf.py` del fork de llama.cpp).
  3. Fusion en memoria/disco (`W' = bf16(W + scale * B@A)`) y verificacion de paridad de logits.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def official_peft_prefix(layer_subpath: str) -> str:
    """Normaliza `model.layers.N...` o `model.language_model.layers.N...` -> `base_model.model.model.language_model.layers.N...`."""
    if layer_subpath.startswith("model.language_model."):
        return "base_model.model." + layer_subpath
    if layer_subpath.startswith("model."):
        return "base_model.model.model.language_model." + layer_subpath[len("model."):]
    if layer_subpath.startswith("layers."):
        return "base_model.model.model.language_model." + layer_subpath
    raise ValueError(f"ruta inesperada en el estado LoRA: {layer_subpath}")


def state_to_peft(state: dict[str, torch.Tensor], meta: dict, base_model_name: str, out_dtype: torch.dtype | None = None) -> tuple[dict[str, torch.Tensor], dict]:
    """Convierte tensores de `heal_lib` al dict PEFT oficial + adapter_config.json."""
    peft: dict[str, torch.Tensor] = {}
    targets: set[str] = set()
    ks = set(state)

    for k in sorted(ks):
        m_lin = re.fullmatch(r"(.*)\.lora_A", k)
        if m_lin:
            base = m_lin.group(1)
            kb = f"{base}.lora_B"
            assert kb in ks, f"falta {kb}"
            pre = official_peft_prefix(base)
            A = state[k] if out_dtype is None else state[k].to(out_dtype)
            B = state[kb] if out_dtype is None else state[kb].to(out_dtype)
            peft[f"{pre}.lora_A.weight"] = A.contiguous()
            peft[f"{pre}.lora_B.weight"] = B.contiguous()
            targets.add(base.rsplit(".", 1)[-1])
            continue

        m_exp = re.fullmatch(r"(.*\.mlp\.experts)\.parametrizations\.(gate_up_proj|down_proj)\.0\.A", k)
        if m_exp:
            base_exp, attr = m_exp.group(1), m_exp.group(2)
            kb = k[:-1] + "B"
            assert kb in ks, f"falta {kb}"
            A = state[k] if out_dtype is None else state[k].to(out_dtype)
            B = state[kb] if out_dtype is None else state[kb].to(out_dtype)
            pre = official_peft_prefix(base_exp)
            E = A.shape[0]
            if attr == "gate_up_proj":
                half = B.shape[1] // 2
                for e in range(E):
                    ae = A[e].contiguous()
                    peft[f"{pre}.{e}.gate_proj.lora_A.weight"] = ae
                    peft[f"{pre}.{e}.gate_proj.lora_B.weight"] = B[e, :half, :].contiguous().clone()
                    peft[f"{pre}.{e}.up_proj.lora_A.weight"] = ae.clone()
                    peft[f"{pre}.{e}.up_proj.lora_B.weight"] = B[e, half:, :].contiguous().clone()
                targets.update(["gate_proj", "up_proj"])
            else:
                for e in range(E):
                    peft[f"{pre}.{e}.down_proj.lora_A.weight"] = A[e].contiguous()
                    peft[f"{pre}.{e}.down_proj.lora_B.weight"] = B[e].contiguous()
                targets.add("down_proj")

    r = int(meta.get("r") or next(v.shape[0] for k, v in peft.items() if k.endswith(".lora_A.weight")))
    scale = float(meta.get("lora_scale", 2.0))
    alpha = int(round(scale * r))
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_name,
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(targets),
        "fan_in_fan_out": False,
        "inference_mode": True,
    }
    return peft, cfg


def export_peft(state_path: Path, out_dir: Path, base_model_name: str, out_dtype: torch.dtype | None = None) -> Path:
    with safe_open(str(state_path), "pt") as f:
        meta = {k: json.loads(v) for k, v in (f.metadata() or {}).items()}
        state = {k: f.get_tensor(k).clone() for k in f.keys()}
    peft, cfg = state_to_peft(state, meta, base_model_name, out_dtype=out_dtype)
    del state
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(peft, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return out_dir


def merge_peft_into_model(base_model: torch.nn.Module, peft_dir: Path) -> torch.nn.Module:
    """Fusiona un adaptador PEFT oficial en una copia en memoria del modelo base (CausalLM o ConditionalGeneration)."""
    merged = copy.deepcopy(base_model)
    cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    with safe_open(str(peft_dir / "adapter_model.safetensors"), "pt") as f:
        sd = {k: f.get_tensor(k).clone() for k in f.keys()}
    params = dict(merged.named_parameters())

    def resolve_key(raw_path: str) -> str:
        # base_model.model.model.language_model.layers.N... -> intenta coincidir con el modelo en memoria
        if raw_path in params:
            return raw_path
        alt = raw_path.replace("model.language_model.", "model.", 1)
        if alt in params:
            return alt
        raise KeyError(f"tensor base no encontrado para {raw_path}")

    with torch.no_grad():
        # lineales normales
        for k in sorted(sd):
            if not k.endswith(".lora_A.weight") or ".mlp.experts." in k:
                continue
            sub = k[len("base_model.model."): -len(".lora_A.weight")]
            kb = k[: -len(".lora_A.weight")] + ".lora_B.weight"
            w_key = resolve_key(f"{sub}.weight")
            w = params[w_key]
            delta = scale * (sd[kb].float() @ sd[k].float())
            w.data.copy_((w.data.float() + delta).to(w.dtype))

        # expertos por separado -> tensor fusionado [E, 2*I, H] y [E, H, I]
        exp_prefixes = sorted({
            k[len("base_model.model."):].split(".mlp.experts.")[0] + ".mlp.experts"
            for k in sd if ".mlp.experts." in k
        })
        for ep in exp_prefixes:
            gu_key = resolve_key(f"{ep}.gate_up_proj")
            dn_key = resolve_key(f"{ep}.down_proj")
            gu, dn = params[gu_key], params[dn_key]
            E, two_i, _ = gu.shape
            half = two_i // 2
            for e in range(E):
                p_pre = f"base_model.model.{ep}.{e}"
                if f"{p_pre}.gate_proj.lora_A.weight" in sd:
                    dg = scale * (sd[f"{p_pre}.gate_proj.lora_B.weight"].float() @ sd[f"{p_pre}.gate_proj.lora_A.weight"].float())
                    du = scale * (sd[f"{p_pre}.up_proj.lora_B.weight"].float() @ sd[f"{p_pre}.up_proj.lora_A.weight"].float())
                    gu.data[e, :half, :].copy_((gu.data[e, :half, :].float() + dg).to(gu.dtype))
                    gu.data[e, half:, :].copy_((gu.data[e, half:, :].float() + du).to(gu.dtype))
                if f"{p_pre}.down_proj.lora_A.weight" in sd:
                    dd = scale * (sd[f"{p_pre}.down_proj.lora_B.weight"].float() @ sd[f"{p_pre}.down_proj.lora_A.weight"].float())
                    dn.data[e].copy_((dn.data[e].float() + dd).to(dn.dtype))
    return merged


@torch.no_grad()
def check_logit_parity(lora_model: torch.nn.Module, merged_model: torch.nn.Module, input_ids: torch.Tensor) -> dict:
    lora_model.eval()
    merged_model.eval()
    la = lora_model(input_ids=input_ids, use_cache=False).logits.float()
    lb = merged_model(input_ids=input_ids, use_cache=False).logits.float()
    diff = (la - lb).abs()
    pa = F.log_softmax(la, dim=-1)
    pb = F.softmax(lb, dim=-1)
    kl = float((pb * (torch.log(pb.clamp_min(1e-30)) - pa)).sum(-1).mean())
    return {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()), "kl": kl}


def export_gguf(peft_dir: Path, base_dir: Path, outfile: Path, outtype: str = "bf16",
                llama_cpp_dir: Path = REPO.parent / "llama.cpp",
                bin_qwen4_dir: Path = REPO / "b3_4_qwen4_9b_surgery" / "bin-qwen4") -> Path:
    script = llama_cpp_dir / "convert_lora_to_gguf.py"
    if not script.is_file():
        raise FileNotFoundError(f"no existe {script}")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", NO_LOCAL_GGUF="1")
    outfile.parent.mkdir(parents=True, exist_ok=True)
    # Pre-cargar conversion/gguf desde bin-qwen4 (soporta Qwen4MoeForConditionalGeneration y LoRA en GDN)
    runner = (
        "import sys; "
        f"sys.path[:0] = [{str(bin_qwen4_dir)!r}, {str(bin_qwen4_dir / 'gguf-py')!r}, {str(llama_cpp_dir)!r}]; "
        "import gguf, conversion; "
        "from conversion.qwen4exp import Qwen4ExpTextModel; "
        "Qwen4ExpTextModel.no_mtp = True; "
        f"sys.argv = [{str(script)!r}, '--base', {str(base_dir)!r}, '--outtype', {outtype!r}, "
        f"'--outfile', {str(outfile)!r}, {str(peft_dir)!r}]; "
        f"exec(compile(open({str(script)!r}, encoding='utf-8').read(), {str(script)!r}, 'exec'), "
        "{'__name__': '__main__', '__file__': " + repr(str(script)) + "})"
    )
    r = subprocess.run([sys.executable, "-c", runner], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"convert_lora_to_gguf fallo rc={r.returncode}: {r.stderr[-1000:]}")
    return outfile


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--out-peft", type=Path, required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--dtype", choices=("keep", "bfloat16", "float16", "float32"), default="keep")
    ap.add_argument("--gguf-out", type=Path, default=None)
    ap.add_argument("--base-config-dir", type=Path, default=None)
    ap.add_argument("--gguf-outtype", default="bf16")
    a = ap.parse_args()
    dt = None if a.dtype == "keep" else {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[a.dtype]
    export_peft(a.state, a.out_peft, a.base_model, out_dtype=dt)
    if a.gguf_out:
        if not a.base_config_dir:
            raise SystemExit("--gguf-out requiere --base-config-dir")
        export_gguf(a.out_peft, a.base_config_dir, a.gguf_out, outtype=a.gguf_outtype)
    print(json.dumps({"peft_dir": str(a.out_peft), "gguf": str(a.gguf_out) if a.gguf_out else None}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
