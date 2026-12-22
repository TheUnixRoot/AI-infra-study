#!/usr/bin/env python3
"""S2 de Exp002: construye físicamente el alumno a partir del plan de `lab.py stats` (mismas operaciones que S1 emula, ahora recortando).

Orden: fusión/poda dentro de cada capa (lab.edit_layer) -> se quitan las unidades -> cambio de base del residual -> capas -> vocabulario
-> atado del embedding. Canales del residual: con Q (d x k ortonormal; para la máscara, columnas de la identidad) los escritores pasan a
Q^T W, los lectores a W·diag(γ)·Q y las normas RMS quedan con peso sqrt(d/k). Con eso el alumno da los MISMOS logits que la emulación.

    python materialize.py --teacher DIR --plan W/plan.pt --arm A --ops ffn=merge,head=merge,chan=merge --drop 9,11 --tie head --out DIR
    python materialize.py ... --arm B --keep-ids keep_ids_98304.json --tokenizer tokenizer_98304.json
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402

SHARD_BYTES = 2 * 1024 ** 3


def basis(plan, kind: str | None, d: int) -> torch.Tensor | None:
    if not kind:
        return None
    what, val = plan["chan"][kind]
    if what == "basis":
        return val.clone()
    return torch.eye(d)[:, val.bool()]


def layer_tensors(tc: lab.Teacher, l: int, ops: dict, plan, Q: torch.Tensor | None) -> dict:
    w = lab.edit_layer(tc, tc.layer(l), l, {"ffn": ops.get("ffn"), "head": ops.get("head")}, plan)
    keep_ffn = torch.arange(tc.ffn)
    if ops.get("ffn"):
        mask = torch.ones(tc.ffn, dtype=torch.bool)
        mask[plan["layers"][l]["ffn"][ops["ffn"]]["b"]] = False
        keep_ffn = keep_ffn[mask]
    keep_q = torch.ones(tc.nh, dtype=torch.bool)
    if ops.get("head"):
        keep_q[[r["b"] for r in plan["layers"][l]["head"][ops["head"]]]] = False
    rows_q = torch.cat([torch.arange(h * tc.hd, (h + 1) * tc.hd) for h in range(tc.nh) if keep_q[h]])
    q = w["q"].cpu()[rows_q]
    o = w["o"].cpu()[:, rows_q]
    gate, up, down = w["gate"].cpu()[keep_ffn], w["up"].cpu()[keep_ffn], w["down"].cpu()[:, keep_ffn]
    k, v, n1, n2 = w["k"].cpu(), w["v"].cpu(), w["n1"].cpu(), w["n2"].cpu()
    if Q is not None:
        scale = math.sqrt(tc.d / Q.shape[1])
        q, k, v = (m * n1[None, :] @ Q for m in (q, k, v))
        gate, up = (m * n2[None, :] @ Q for m in (gate, up))
        o, down = Q.T @ o, Q.T @ down
        n1 = n2 = torch.full((Q.shape[1],), scale)
    return {"input_layernorm": n1, "post_attention_layernorm": n2, "self_attn.q_proj": q, "self_attn.k_proj": k, "self_attn.v_proj": v,
            "self_attn.o_proj": o, "self_attn.q_norm": w["qn"].cpu(), "self_attn.k_norm": w["kn"].cpu(), "mlp.gate_proj": gate, "mlp.up_proj": up,
            "mlp.down_proj": down}


class ShardWriter:
    def __init__(self, out: Path):
        self.out, self.buf, self.size, self.files, self.map = out, {}, 0, [], {}

    def add(self, name: str, t: torch.Tensor):
        t = t.to(torch.bfloat16).contiguous().clone()
        self.buf[name] = t
        self.size += t.numel() * 2
        if self.size >= SHARD_BYTES:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        fn = f"model-{len(self.files) + 1:05d}.safetensors"
        save_file(self.buf, str(self.out / fn), metadata={"format": "pt"})
        self.files.append(fn)
        self.map.update({k: fn for k in self.buf})
        self.buf, self.size = {}, 0

    def close(self):
        self.flush()
        total = sum((self.out / f).stat().st_size for f in self.files)
        (self.out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": self.map}, indent=1),
                                                               encoding="utf-8")


def build(teacher: str, plan, out: Path, ops: dict, drop: list[int], tie: str, keep_ids: np.ndarray | None = None,
          tokenizer: str | None = None, pad_rows: int = 0) -> dict:
    tc = lab.Teacher(teacher, "cpu")
    out.mkdir(parents=True, exist_ok=True)
    Q = basis(plan, ops.get("chan"), tc.d)
    w = ShardWriter(out)
    emb, head = tc.t("model.embed_tokens.weight"), tc.t("lm_head.weight")
    gain = tc.t("model.norm.weight")
    if keep_ids is not None:
        idx = torch.from_numpy(np.minimum(keep_ids, emb.shape[0] - 1))
        emb, head = emb[idx], head[idx]
    if Q is not None:
        emb = emb @ Q
        head = head * gain[None, :] @ Q
        gain = torch.full((Q.shape[1],), math.sqrt(tc.d / Q.shape[1]))
    if tie == "head":                       # la matriz de salida sale del embedding de entrada
        shared = emb
    elif tie == "emb":                      # el embedding de entrada sale de la matriz de salida
        shared = head
    elif tie == "none":
        shared = None
    else:
        raise SystemExit(f"atado desconocido: {tie}")
    if shared is None:
        w.add("model.embed_tokens.weight", emb)
        w.add("lm_head.weight", head)
    else:
        w.add("model.embed_tokens.weight", shared)
    w.add("model.norm.weight", gain)
    del emb, head, shared
    kept_layers = [l for l in range(tc.L) if l not in set(drop)]
    shape = None
    for new, l in enumerate(kept_layers):
        ts = layer_tensors(tc, l, ops, plan, Q)
        for name, t in ts.items():
            w.add(f"model.layers.{new}.{name}.weight", t)
        shape = ts
    w.close()
    cfg = dict(tc.cfg)
    cfg.update(num_hidden_layers=len(kept_layers), hidden_size=int(shape["mlp.down_proj"].shape[0]),
               intermediate_size=int(shape["mlp.gate_proj"].shape[0]), num_attention_heads=int(shape["self_attn.q_proj"].shape[0] // tc.hd),
               head_dim=tc.hd, tie_word_embeddings=tie != "none", torch_dtype="bfloat16", architectures=["Qwen3ForCausalLM"])
    cfg.pop("dtype", None)
    if "layer_types" in cfg:
        cfg["layer_types"] = cfg["layer_types"][:len(kept_layers)]
    if "max_window_layers" in cfg:
        cfg["max_window_layers"] = len(kept_layers)
    if keep_ids is not None:
        cfg["vocab_size"] = int(len(keep_ids))
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    for f in ("tokenizer_config.json", "special_tokens_map.json"):
        if (Path(teacher) / f).exists():
            shutil.copy(Path(teacher) / f, out / f)
    src_tok = Path(tokenizer) if tokenizer else Path(teacher) / "tokenizer.json"
    if src_tok.exists():
        shutil.copy(src_tok, out / "tokenizer.json")
    info = {"ops": ops, "drop": drop, "tie": tie, "vocab": cfg.get("vocab_size"), "layers": len(kept_layers), "hidden": cfg["hidden_size"],
            "ffn": cfg["intermediate_size"], "heads": cfg["num_attention_heads"], "kv": cfg["num_key_value_heads"],
            "params": int(sum(int(np.prod(lab.safe_open(str(out / fn), framework="pt").get_slice(k).get_shape()))
                              for k, fn in w.map.items()))}
    (out / "materialize.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--ops", default="ffn=merge,head=merge,chan=merge")
    ap.add_argument("--drop", default="", help="capas del profesor a quitar, separadas por comas")
    ap.add_argument("--tie", choices=["head", "emb", "none"], required=True)
    ap.add_argument("--keep-ids")
    ap.add_argument("--tokenizer")
    a = ap.parse_args()
    if (a.arm == "B") != bool(a.keep_ids and a.tokenizer):
        ap.error("el brazo B necesita --keep-ids y --tokenizer; el A no los admite")
    ops = dict(kv.split("=") for kv in a.ops.split(",") if kv)
    keep = np.array(json.loads(Path(a.keep_ids).read_text(encoding="utf-8")), dtype=np.int64) if a.keep_ids else None
    plan = torch.load(a.plan, weights_only=False)
    with torch.inference_mode():
        info = build(a.teacher, plan, Path(a.out), ops, [int(x) for x in a.drop.split(",") if x], a.tie, keep, a.tokenizer)
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
