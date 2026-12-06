#!/usr/bin/env python
"""Fusiona el estado entrenable del healing Nivel 1 sobre Qwen4-9B-v2-BF16 y escribe un checkpoint NUEVO (v3). Local, CPU, 0 EUR.

  python merge_heal_n1.py --base out/Qwen4-9B-v2-BF16 --state <heal_state_best.safetensors> --out out/Qwen4-9B-v3-BF16 [--round nearest|stochastic]

El estado (safetensors, ~1,4 GB) contiene SOLO los tensores entrenados, con los nombres del modelo en memoria:
  - `<ruta>.lora_A` / `.lora_B`                              LoRA de un nn.Linear  -> W' = W + escala * B@A         (`<ruta>.weight`)
  - `<capa>.mlp.experts.parametrizations.<t>.0.A` / `.B`     LoRA por experto      -> W'[e] = W[e] + escala * B[e]@A[e]  (`<capa>.mlp.experts.<t>`)
  - cualquier otro nombre                                    tensor entrenado entero (tabla PLE, routers, HC, proyecciones PLE, normas)
La suma se hace en fp32 y se redondea UNA vez a la dtype del checkpoint (`nearest`, el mismo redondeo que usa el entrenamiento para los
expertos) o con redondeo estocastico (`stochastic`, conserva en esperanza los deltas menores que medio ULP de BF16). Los tensores sin
cambios se copian bit a bit. NUNCA escribe sobre v1 ni sobre la base: el destino debe ser un directorio nuevo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import zlib
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
SIDE_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json", "tiktoken.model", "tokenization_qwen4.py",
              "encoding_qwen4.py", "tokenizer_config.json", "README-tokenizer.md")


def stochastic_round(x32: torch.Tensor, dtype: torch.dtype, seed: int) -> torch.Tensor:
    """Redondeo estocastico fp32 -> bf16 (si dtype es bf16): suma ruido de 16 bits a la representacion y trunca. Los valores ya
    representables en bf16 no cambian."""
    if dtype != torch.bfloat16:
        return x32.to(dtype)
    g = torch.Generator().manual_seed(seed)
    bits = x32.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, generator=g)
    return ((bits + noise) & -65536).view(torch.float32).to(torch.bfloat16)


def classify(keys: list[str]):
    """-> (linear_lora {base_path: (kA, kB)}, expert_lora {(prefix, attr): (kA, kB)}, full {state_key: checkpoint_key})."""
    ks = set(keys)
    lin, exp, full = {}, {}, {}
    for k in keys:
        m = re.fullmatch(r"(.*)\.lora_A", k)
        if m:
            assert f"{m.group(1)}.lora_B" in ks, k
            lin[m.group(1)] = (k, f"{m.group(1)}.lora_B")
            continue
        m = re.fullmatch(r"(.*\.mlp\.experts)\.parametrizations\.(gate_up_proj|down_proj)\.0\.A", k)
        if m:
            kb = k[:-1] + "B"
            assert kb in ks, k
            exp[(m.group(1), m.group(2))] = (k, kb)
            continue
        if re.search(r"\.lora_B$|\.parametrizations\.(gate_up_proj|down_proj)\.0\.B$", k):
            continue
        full[k] = k.replace("ngram_embedding.weight", "ngram_embedding.shard_0.weight")
    return lin, exp, full


def merge(base: Path, state_path: Path, out: Path, rounding: str = "nearest", force: bool = False, seed: int = 0, log=print) -> dict:
    base, out = Path(base).resolve(), Path(out).resolve()
    if out == base or out.name in ("Qwen4-9B-BF16", "Qwen4-9B-v2-BF16"):
        raise SystemExit("PROHIBIDO escribir sobre v1/v2 o sobre la base")
    if out.exists() and any(out.iterdir()) and not force:
        raise SystemExit(f"{out} no esta vacio (usa --force o un directorio nuevo)")
    out.mkdir(parents=True, exist_ok=True)
    with safe_open(str(state_path), "pt") as f:
        meta = {k: json.loads(v) for k, v in (f.metadata() or {}).items()}
    scale = float(meta.get("lora_scale", 2.0))
    state = load_file(str(state_path))
    lin, exp, full = classify(list(state))
    wm = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    targets = {f"{p}.weight": ("lin", p) for p in lin} | {f"{p}.{a}": ("exp", (p, a)) for p, a in exp} | {v: ("full", k) for k, v in full.items()}
    missing = [t for t in targets if t not in wm]
    if missing:
        raise SystemExit(f"{len(missing)} tensores del estado no existen en la base, p. ej. {missing[:3]}")
    changed = {"lin": 0, "exp": 0, "full": 0}
    for fn in sorted(set(wm.values())):
        t = load_file(str(base / fn))
        for key in [k for k in t if k in targets]:
            kind, ref = targets[key]
            W = t[key]
            if kind == "full":
                new = state[ref].to(W.dtype)
                assert new.shape == W.shape, (key, new.shape, W.shape)
            else:
                if kind == "lin":
                    kA, kB = lin[ref]
                    delta = scale * (state[kB].float() @ state[kA].float())
                else:
                    kA, kB = exp[ref]
                    delta = scale * torch.einsum("eor,eri->eoi", state[kB].float(), state[kA].float())
                assert delta.shape == W.shape, (key, delta.shape, W.shape)
                x = W.float() + delta
                new = x.to(W.dtype) if rounding == "nearest" else stochastic_round(x, W.dtype, seed + zlib.crc32(key.encode()))
            t[key] = new.contiguous()
            changed[kind] += 1
        save_file(t, str(out / fn), metadata={"format": "pt"})
        log(f"  {fn}: escrito")
        del t
    for fn in SIDE_FILES:
        if (base / fn).exists():
            shutil.copy2(base / fn, out / fn)
    if (base / "tokenizer-compat").is_dir():
        shutil.copytree(base / "tokenizer-compat", out / "tokenizer-compat", dirs_exist_ok=True)
    sha = hashlib.sha256(Path(state_path).read_bytes()).hexdigest()
    prov = {"base": base.name, "state_sha256": sha, "rounding": rounding, "lora_scale": scale, "tensors_changed": changed,
            "state_meta": meta, "note": "v3 = v2 + estado entrenable del healing Nivel 1 (los LoRA van fusionados; no hay adaptadores)"}
    (out / "v3_provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    missing_total = [t for t in targets if t not in wm]
    assert not missing_total
    return prov


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=ROOT / "out" / "Qwen4-9B-v2-BF16")
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "Qwen4-9B-v3-BF16")
    ap.add_argument("--round", dest="rounding", choices=("nearest", "stochastic"), default="nearest")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    prov = merge(a.base, a.state, a.out, a.rounding, a.force)
    print(json.dumps({k: prov[k] for k in ("base", "rounding", "lora_scale", "tensors_changed")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
