"""Contrato compacto de plan de cirugía MoE (Opción A) compartido entre CPU local y cpu_surgery.py en Modal."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch


def save_surgery_plan(
    out_npz: Path,
    out_json: Path,
    keep_layers: np.ndarray,
    scales_layers: np.ndarray,
    gate_scales_layers: np.ndarray | None,
    layer_clusters: list[list[dict[str, Any]]],
    meta: dict[str, Any],
) -> None:
    """Guarda el plan compacto (indices, escalas, escalas opcionales de gate y fusiones HC-SMoE) en NPZ+JSON."""
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "keep": np.asarray(keep_layers, dtype=np.int64),
        "scales": np.asarray(scales_layers, dtype=np.float32),
    }
    if gate_scales_layers is not None:
        arrays["gate_scales"] = np.asarray(gate_scales_layers, dtype=np.float32)
    merged_spec: list[dict[str, Any]] = []
    for l_idx, cl_list in enumerate(layer_clusters):
        for c in cl_list:
            m_clean = []
            for m_item in c["members"]:
                pkey = f"perm_l{l_idx}_p{c['pivot_pos']}_j{m_item['drop_expert']}"
                arrays[pkey] = np.asarray(m_item["perm"], dtype=np.uint16)
                m_clean.append(
                    {
                        "drop_expert": int(m_item["drop_expert"]),
                        "w_j": float(m_item["w_j"]),
                        "cos": float(m_item["cos"]),
                        "perm_key": pkey,
                    }
                )
            merged_spec.append(
                {
                    "layer": int(l_idx),
                    "pivot_pos": int(c["pivot_pos"]),
                    "pivot_expert": int(c["pivot_expert"]),
                    "w_i": float(c["w_i"]),
                    "members": m_clean,
                }
            )
    arrays["merged_spec_json"] = np.array(json.dumps(merged_spec))
    tmp = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out_npz)
    out_json.write_text(json.dumps({**meta, "n_merged_clusters": len(merged_spec)}, indent=1), encoding="utf-8")


def load_surgery_plan(npz_path: Path) -> dict[str, Any]:
    z = np.load(npz_path, allow_pickle=False)
    merged = json.loads(str(z["merged_spec_json"])) if "merged_spec_json" in z.files else []
    clusters_by_layer: dict[int, list[dict[str, Any]]] = {}
    for c in merged:
        c2 = {
            "pivot_pos": int(c["pivot_pos"]),
            "pivot_expert": int(c["pivot_expert"]),
            "w_i": float(c["w_i"]),
            "members": [
                {
                    "drop_expert": int(m["drop_expert"]),
                    "w_j": float(m["w_j"]),
                    "perm": z[m["perm_key"]].copy(),
                }
                for m in c["members"]
            ],
        }
        clusters_by_layer.setdefault(int(c["layer"]), []).append(c2)
    return {
        "keep": z["keep"].copy(),
        "scales": z["scales"].copy(),
        "gate_scales": z["gate_scales"].copy() if "gate_scales" in z.files else None,
        "clusters_by_layer": clusters_by_layer,
    }


def apply_plan_single_tensor(
    l_idx: int,
    kind: str,
    ten: torch.Tensor,
    plan: dict[str, Any],
) -> torch.Tensor:
    """Aplica el plan de cirugía a un tensor fuente único (`gate`, `gate_up_proj`, o `down_proj`) en FP32 -> dtype original."""
    kt = torch.as_tensor(plan["keep"][l_idx], dtype=torch.long)
    out = ten[kt].float().clone()
    clusters = plan["clusters_by_layer"].get(l_idx, [])
    if kind == "gate":
        if plan.get("gate_scales") is not None:
            gs = torch.as_tensor(plan["gate_scales"][l_idx], dtype=torch.float32)
            out = out * gs[:, None]
        return out.to(ten.dtype).contiguous()

    if kind == "gate_up_proj":
        I = ten.shape[1] // 2
        for c in clusters:
            piv_pos, piv_e, w_i = int(c["pivot_pos"]), int(c["pivot_expert"]), float(c["w_i"])
            assert int(plan["keep"][l_idx][piv_pos]) == piv_e
            acc = w_i * ten[piv_e].float()
            for mem in c["members"]:
                perm = torch.as_tensor(mem["perm"].astype(np.int64), dtype=torch.long)
                p_gu = torch.cat([perm, I + perm])
                acc += float(mem["w_j"]) * ten[int(mem["drop_expert"])][p_gu].float()
            out[piv_pos] = acc
        return out.to(ten.dtype).contiguous()

    if kind == "down_proj":
        for c in clusters:
            piv_pos, piv_e, w_i = int(c["pivot_pos"]), int(c["pivot_expert"]), float(c["w_i"])
            assert int(plan["keep"][l_idx][piv_pos]) == piv_e
            acc = w_i * ten[piv_e].float()
            for mem in c["members"]:
                perm = torch.as_tensor(mem["perm"].astype(np.int64), dtype=torch.long)
                acc += float(mem["w_j"]) * ten[int(mem["drop_expert"])][:, perm].float()
            out[piv_pos] = acc
        scales = torch.as_tensor(plan["scales"][l_idx], dtype=torch.float32)
        out = out * scales[:, None, None]
        return out.to(ten.dtype).contiguous()

    raise ValueError(f"kind desconocido: {kind}")


def apply_plan_to_layer_tensors(
    l_idx: int,
    gate_w: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    plan: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aplica exactamente un plan de cirugía a los tensores [256, ...] de la capa `l_idx` (en FP32 -> dtype original)."""
    return (
        apply_plan_single_tensor(l_idx, "gate", gate_w, plan),
        apply_plan_single_tensor(l_idx, "gate_up_proj", w_gu, plan),
        apply_plan_single_tensor(l_idx, "down_proj", w_dn, plan),
    )
