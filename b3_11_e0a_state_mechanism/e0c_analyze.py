#!/usr/bin/env python3
"""E0c: análisis congelado (lab B3.11). Pre-registro: PREREGISTRATION_E0c.md. Solo numpy.

Tres preguntas a 32K, con la aguja en d = 0.25 y 0.5 (donde la forense de `gdp_v1` vio sus fallos):
  C'  ¿falla el control positivo `gdp_v1` frente a `gdn` con los mismos prompts?
  H1g ¿la huella de `gdp_v2` (máximo por capa de ||S|| con relleno repetitivo > natural) aparece con otras repeticiones?
  H3  ¿`gdp_v2` pierde margen frente a `gdn` con relleno repetitivo más que con natural?
Reutiliza `layer_max` de `e0a32_analyze` (congelado en e0a32-prereg; importado, sin cambios).
Los umbrales son las constantes de cabecera: no se editan tras ver datos (cambios a DEVIATIONS.md).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e0a32_analyze import layer_max  # noqa: E402

MODELS = ("gdn", "gdp_v1", "gdp_v2")
R_FILLERS = ("R1", "R2", "R3")
FILLERS = R_FILLERS + ("N",)
DEPTHS = (0.25, 0.5)
SEEDS = (8, 9)                 # nuevas: E0a usó 0-2 y E0a-32K 3-7
LENGTH = 32768
HOT_LAYER = 25                 # capa de la huella en E0a-32K

CTRL_MEDIAN_MAX = -1.0         # C': mediana de (margen v1 - margen gdn) en los 16 prompts <= -1 nat
CTRL_MIN_NEG = 12              # C': y v1 por debajo de gdn en >= 12 de 16 (signo unilateral p = 0,038)
H1G_V2_MIN = 1.0               # H1g por texto: los 4 cocientes de v2 > 1
H1G_VS_OTHERS = 2.0            # H1g por texto: mediana de v2 >= 2 x la mayor de gdn y v1
H1G_MIN_TEXTS = 2              # H1g: en al menos 2 de los 3 textos repetitivos
LOC_MIN = 9                    # descriptivo: la capa 25 es el máximo en >= 9 de las 12 celdas R de v2
H3_DR_MAX = -1.0               # H3: mediana de (v2 - gdn) en prompts R <= -1 nat
H3_GAP_MAX = -1.0              # H3: y al menos 1 nat peor que en prompts N


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def prompts():
    return [(f, d, s) for f in FILLERS for d in DEPTHS for s in SEEDS]


def cell_table(records):
    """(model, filler, depth, seed) -> {"layers": {layer: [trazas]}, "heads": set}. Solo L = LENGTH."""
    out = defaultdict(lambda: {"layers": defaultdict(list), "heads": set()})
    for r in records:
        if r["length"] != LENGTH or r.get("depth") is None:
            continue
        c = out[(r["model"], r["filler"], float(r["depth"]), r["seq"])]
        c["layers"][r["layer"]].append(np.asarray(r["norm_trace"], dtype=np.float64))
        c["heads"].add((r["layer"], r["head"]))
    return out


def validity(records, margins):
    problems = []
    cs = cell_table(records)
    ref = {}
    for m in MODELS:
        for f, d, s in prompts():
            c = cs.get((m, f, d, s))
            if c is None:
                problems.append(f"missing cell {m}/{f}/d{d}/seed{s}")
                continue
            ref.setdefault(m, c["heads"])
            if c["heads"] != ref[m]:
                problems.append(f"head set differs in {m}/{f}/d{d}/seed{s}")
    for r in records:
        if any((v is None) or (not math.isfinite(v)) for v in list(r["norm_trace"]) + [r["max_A2"]]):
            problems.append("non-finite value")
            break
    mk = {(x["model"], x["filler"], float(x["depth"]), x["seq"]) for x in margins
          if x.get("depth") is not None and x.get("length") == LENGTH and x.get("precision", "fp32") == "fp32"}
    for m in MODELS:
        for f, d, s in prompts():
            if (m, f, d, s) not in mk:
                problems.append(f"missing margin {m}/{f}/d{d}/seed{s}")
    return problems


def analyze(records, margins):
    out = {"validity_problems": validity(records, margins)}
    if out["validity_problems"]:
        out["verdict"] = "INVALID_INPUT"
        return out
    cs = cell_table(records)
    lnm = {k: layer_max(c) for k, c in cs.items()}
    mg = {(x["model"], x["filler"], float(x["depth"]), x["seq"]): x for x in margins
          if x.get("depth") is not None and x.get("length") == LENGTH and x.get("precision", "fp32") == "fp32"}
    P = prompts()

    # C': control positivo, emparejado por prompt
    diff = np.array([mg[("gdp_v1",) + p]["margin"] - mg[("gdn",) + p]["margin"] for p in P])
    hits = {m: int(sum(bool(mg[(m,) + p]["first_token_hit"]) for p in P)) for m in MODELS}
    out["C_positive_control"] = {
        "median_v1_minus_gdn": float(np.median(diff)), "n_v1_below_gdn": int((diff < 0).sum()), "n_prompts": len(P),
        "by_depth": {str(d): float(np.median([diff[i] for i, p in enumerate(P) if p[1] == d])) for d in DEPTHS},
        "first_token_hits": hits,
        "visible": bool(np.median(diff) <= CTRL_MEDIAN_MAX and (diff < 0).sum() >= CTRL_MIN_NEG)}

    # H1g: la huella con cada texto repetitivo
    per_text = {}
    for r in R_FILLERS:
        ratio = {m: np.array([lnm[(m, r, d, s)][0] / lnm[(m, "N", d, s)][0] for d in DEPTHS for s in SEEDS])
                 for m in MODELS}
        med = {m: float(np.median(v)) for m, v in ratio.items()}
        others = max(med["gdn"], med["gdp_v1"])
        per_text[r] = {"ratio": {m: v.tolist() for m, v in ratio.items()}, "median": med,
                       "v2_vs_max_others": med["gdp_v2"] / others if others > 0 else float("inf"),
                       "supported": bool(np.all(ratio["gdp_v2"] > H1G_V2_MIN) and med["gdp_v2"] >= H1G_VS_OTHERS * others)}
    n_ok = sum(v["supported"] for v in per_text.values())
    out["H1g_generalization"] = {"per_text": per_text, "n_texts_supported": n_ok,
                                 "supported": bool(n_ok >= H1G_MIN_TEXTS)}
    argmax = defaultdict(lambda: defaultdict(int))
    for (m, f, d, s), (_, layer) in lnm.items():
        argmax[f"{m}/{f}"][int(layer)] += 1
    n_hot = sum(1 for (m, f, d, s), (_, layer) in lnm.items() if m == "gdp_v2" and f in R_FILLERS and layer == HOT_LAYER)
    out["H1g_location"] = {"argmax_layer": {k: dict(sorted(v.items())) for k, v in sorted(argmax.items())},
                           "v2_R_cells_at_layer_25": n_hot, "n_v2_R_cells": len(R_FILLERS) * len(DEPTHS) * len(SEEDS),
                           "localized": bool(n_hot >= LOC_MIN), "note": "descriptivo"}

    # H3: ¿pierde v2 frente a gdn más con R que con N?
    dv = {p: mg[("gdp_v2",) + p]["margin"] - mg[("gdn",) + p]["margin"] for p in P}
    d_r = float(np.median([v for p, v in dv.items() if p[0] in R_FILLERS]))
    d_n = float(np.median([v for p, v in dv.items() if p[0] == "N"]))
    out["H3_harm"] = {"median_v2_minus_gdn_R": d_r, "median_v2_minus_gdn_N": d_n, "gap_R_minus_N": d_r - d_n,
                      "supported": bool(d_r <= H3_DR_MAX and d_r - d_n <= H3_GAP_MAX)}

    # Descriptivos
    out["first_token_hits_by_cell"] = {f"{m}/{f}/d{d}": f"{sum(bool(mg[(m, f, d, s)]['first_token_hit']) for s in SEEDS)}"
                                       f"/{len(SEEDS)}" for m in MODELS for f in FILLERS for d in DEPTHS}
    out["median_margin"] = {f"{m}/{f}": float(np.median([mg[(m, f, d, s)]["margin"] for d in DEPTHS for s in SEEDS]))
                            for m in MODELS for f in FILLERS}
    out["median_layer_norm_max"] = {f"{m}/{f}": float(np.median([lnm[(m, f, d, s)][0] for d in DEPTHS for s in SEEDS]))
                                    for m in MODELS for f in FILLERS}

    c, g, h = out["C_positive_control"]["visible"], out["H1g_generalization"]["supported"], out["H3_harm"]["supported"]
    arms = ["fp32_state_accuracy_n200_32K (always: gdn, gdp_v1, gdp_v2; R1 y N; d = 0, 0.25, 0.5)"]
    if c:
        arms.append("v1_beta_clamp_le_1 (intervención sobre el control positivo: la forense ya vio rescate)")
    if g:
        arms.append("v2_norm_cap_layer25 (" + ("confirmatoria" if (h and c) else "exploratoria") + ")")
    out["E0b_arms"] = arms
    if c and g and h:
        out["reading"] = "E0b completo: control visible, huella general y asociada a pérdida de margen"
    elif c:
        out["reading"] = "control visible: E0b con exactitud y la intervención en v1; la huella de v2 no explica daño"
    else:
        out["reading"] = "control no visible: cerrar la línea de mecanismo; E0b solo si interesa la exactitud v2 vs gdn"
    out["verdict"] = "OK"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heads", required=True)
    ap.add_argument("--margins", required=True)
    ap.add_argument("--out", default="e0c_verdict.json")
    a = ap.parse_args(argv)
    res = analyze(load_jsonl(a.heads), load_jsonl(a.margins))
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"verdict={res['verdict']} -> {a.out}")
    for p in res.get("validity_problems", [])[:10]:
        print("  ", p)


if __name__ == "__main__":
    main()
