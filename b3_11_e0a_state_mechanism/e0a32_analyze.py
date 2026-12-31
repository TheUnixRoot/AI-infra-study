#!/usr/bin/env python3
"""E0a-32K: análisis congelado (lab B3.11). Pre-registro: PREREGISTRATION_E0a32.md. Solo numpy.

Pregunta: la huella descriptiva de E0a (en `gdp_v2` el máximo por capa de ||S|| con relleno repetitivo R supera al del
relleno natural N, y en `gdn` y `gdp_v1` no) ¿se confirma con semillas nuevas y llega a 32K? ¿Se ve a 32K el fallo del
control positivo `gdp_v1`?

Entrada: e0a_heads.jsonl y e0a_margins.jsonl de `e0a_run.py` (una línea por modelo x relleno x longitud x semilla x capa
x cabeza; los márgenes con campo `length`). Salida: JSON con validez, H1, H1b, H2, C, exploratorios y brazos de E0b.
Los umbrales son las constantes de cabecera: no se editan tras ver datos (cambios a DEVIATIONS.md).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

MODELS = ("gdn", "gdp_v1", "gdp_v2")
FILLERS = ("R", "N")
LENGTHS = (16384, 24576, 32768)
L32, L24 = 32768, 24576
SEEDS = (3, 4, 5, 6, 7)        # nuevas: E0a usó 0, 1 y 2 (de ahí salió la hipótesis)
LATE_FRAC = 0.25               # norma «tardía» = mediana del último 25 % de la traza (igual que E0a)

V2_RATIO_MIN = 1.0             # H1: cada semilla de v2 con LNmax(R)/LNmax(N) > 1 (5/5: signo p = 1/32)
V2_VS_OTHERS = 2.0             # H1: mediana de v2 >= 2 x la mayor de las medianas de gdn y v1
CONC_HEAD_MAX = 1.10           # H1b: la cabeza mediana de v2 sigue con R/N < 1,10 (efecto concentrado)
GROWTH_V2_MIN = 1.10           # H2: LNmax(R) 24K -> 32K en v2, mediana >= 1,10 y mayor que la de gdn
CTRL_DROP = -1.0               # C: margen R de v1 de 24K a 32K cae al menos 1 nat (mediana)
CTRL_VS_GDN = 0.5              # C: y cae al menos 0,5 nat más que el de gdn
RHO_EXPL = -0.40               # exploratorio E1 (solo se informa)
SEED = 0
N_BOOT = 2000


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def late(trace) -> float:
    n = max(1, int(math.ceil(len(trace) * LATE_FRAC)))
    return float(np.median(np.asarray(trace, dtype=np.float64)[-n:]))


def cells(records):
    """(model, filler, length, seed) -> {"layers": {layer: [traces por cabeza]}, "heads": {(layer, head): late}}."""
    out = defaultdict(lambda: {"layers": defaultdict(list), "heads": {}})
    for r in records:
        c = out[(r["model"], r["filler"], r["length"], r["seq"])]
        c["layers"][r["layer"]].append(np.asarray(r["norm_trace"], dtype=np.float64))
        c["heads"][(r["layer"], r["head"])] = late(r["norm_trace"])
    return out


def layer_max(cell):
    """Máximo sobre capas de la norma tardía EXACTA de la capa: sqrt(sum_h ||S_h||^2) en cada frontera."""
    best, arg = -1.0, None
    for layer, trs in cell["layers"].items():
        full = np.sqrt(np.sum(np.stack(trs, 0) ** 2, axis=0))
        v = late(full)
        if v > best:
            best, arg = v, layer
    return best, arg


def validity(records, margins):
    problems = []
    cs = cells(records)
    heads_ref = {}
    for m in MODELS:
        for f in FILLERS:
            for L in LENGTHS:
                for s in SEEDS:
                    c = cs.get((m, f, L, s))
                    if c is None:
                        problems.append(f"missing cell {m}/{f}/{L}/seed{s}")
                        continue
                    hs = set(c["heads"])
                    heads_ref.setdefault(m, hs)
                    if hs != heads_ref[m]:
                        problems.append(f"head set differs in {m}/{f}/{L}/seed{s}")
    for r in records:
        if any((v is None) or (not math.isfinite(v)) for v in list(r["norm_trace"]) + [r["max_A2"]]):
            problems.append(f"non-finite value in {r['model']}/{r['filler']}/{r['length']}/seed{r['seq']}")
            break
    mk = {(x["model"], x["filler"], x.get("length"), x["seq"]) for x in margins if x.get("precision", "fp32") == "fp32"}
    for m in MODELS:
        for f in FILLERS:
            for L in LENGTHS:
                for s in SEEDS:
                    if (m, f, L, s) not in mk:
                        problems.append(f"missing margin {m}/{f}/{L}/seed{s}")
    return problems


def spearman(x, y):
    def rank(a):
        a = np.asarray(a, dtype=np.float64)
        order = a.argsort(kind="mergesort")
        r = np.empty(len(a))
        r[order] = np.arange(len(a))
        for v in np.unique(a):            # empates: rango medio
            idx = a == v
            r[idx] = r[idx].mean()
        return r
    if len(x) < 3:
        return float("nan")
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def analyze(records, margins):
    out = {"validity_problems": validity(records, margins)}
    if out["validity_problems"]:
        out["verdict"] = "INVALID_INPUT"
        return out
    cs = cells(records)
    lnm = {k: layer_max(c) for k, c in cs.items()}
    mg = {(x["model"], x["filler"], x["length"], x["seq"]): x for x in margins if x.get("precision", "fp32") == "fp32"}

    # Cocientes por semilla (R y N de la misma semilla comparten clave; el relleno N es otro tramo de texto).
    ratio = {(m, L): np.array([lnm[(m, "R", L, s)][0] / lnm[(m, "N", L, s)][0] for s in SEEDS])
             for m in MODELS for L in LENGTHS}
    med = {k: float(np.median(v)) for k, v in ratio.items()}

    def h1(L):
        v2 = ratio[("gdp_v2", L)]
        others = max(med[("gdn", L)], med[("gdp_v1", L)])
        return {"ratio_by_seed": {m: ratio[(m, L)].tolist() for m in MODELS},
                "median_ratio": {m: med[(m, L)] for m in MODELS},
                "v2_all_seeds_gt_1": bool(np.all(v2 > V2_RATIO_MIN)),
                "v2_vs_max_others": med[("gdp_v2", L)] / others if others > 0 else float("inf"),
                "supported": bool(np.all(v2 > V2_RATIO_MIN) and med[("gdp_v2", L)] >= V2_VS_OTHERS * others)}
    out["H1_32K"] = h1(L32)
    out["H1_24K_replication"] = h1(L24)
    out["H1_16K_descriptive"] = h1(16384)

    # H1b: ¿concentrado? cabeza mediana de v2 (cabezas con denominador 0 fuera, contadas)
    head_meds, zeros = [], 0
    for s in SEEDS:
        hr, hn = cs[("gdp_v2", "R", L32, s)]["heads"], cs[("gdp_v2", "N", L32, s)]["heads"]
        rs = []
        for k in hr:
            if hn[k] > 0:
                rs.append(hr[k] / hn[k])
            else:
                zeros += 1
        head_meds.append(float(np.median(rs)))
    out["H1b_concentration"] = {"v2_head_median_ratio_by_seed": head_meds, "excluded_zero_heads": zeros,
                                "median": float(np.median(head_meds)),
                                "supported": bool(out["H1_32K"]["supported"] and np.median(head_meds) < CONC_HEAD_MAX)}

    # H2: crecimiento 24K -> 32K del máximo por capa con R
    growth = {m: np.array([lnm[(m, "R", L32, s)][0] / lnm[(m, "R", L24, s)][0] for s in SEEDS]) for m in MODELS}
    gmed = {m: float(np.median(v)) for m, v in growth.items()}
    out["H2_growth_24K_32K"] = {"growth_by_seed": {m: v.tolist() for m, v in growth.items()}, "median": gmed,
                                "supported": bool(gmed["gdp_v2"] >= GROWTH_V2_MIN and gmed["gdp_v2"] > gmed["gdn"])}

    # C: control positivo (margen R de v1 de 24K a 32K)
    def drop(m):
        return np.array([mg[(m, "R", L32, s)]["margin"] - mg[(m, "R", L24, s)]["margin"] for s in SEEDS])
    d = {m: drop(m) for m in MODELS}
    dmed = {m: float(np.median(v)) for m, v in d.items()}
    out["C_positive_control"] = {
        "margin_drop_R_24K_to_32K_by_seed": {m: v.tolist() for m, v in d.items()}, "median": dmed,
        "visible": bool(dmed["gdp_v1"] <= CTRL_DROP and dmed["gdp_v1"] <= dmed["gdn"] - CTRL_VS_GDN)}

    # Descriptivos y exploratorios
    hits = defaultdict(list)
    for (m, f, L, s), x in mg.items():
        if s in SEEDS:
            hits[f"{m}/{f}/{L}"].append(bool(x["first_token_hit"]))
    out["first_token_hits"] = {k: f"{sum(v)}/{len(v)}" for k, v in sorted(hits.items())}
    out["median_margin"] = {f"{m}/{f}/{L}": float(np.median([mg[(m, f, L, s)]["margin"] for s in SEEDS]))
                            for m in MODELS for f in FILLERS for L in LENGTHS}
    out["median_layer_norm_max"] = {f"{m}/{f}/{L}": float(np.median([lnm[(m, f, L, s)][0] for s in SEEDS]))
                                    for m in MODELS for f in FILLERS for L in LENGTHS}
    argmax = defaultdict(lambda: defaultdict(int))
    for (m, f, L, s), (_, layer) in lnm.items():
        if L == L32 and s in SEEDS:
            argmax[f"{m}/{f}"][int(layer)] += 1
    out["E2_argmax_layer_32K"] = {k: dict(sorted(v.items())) for k, v in sorted(argmax.items())}
    xs = [lnm[("gdp_v2", "R", L, s)][0] for L in LENGTHS for s in SEEDS]
    ys = [mg[("gdp_v2", "R", L, s)]["margin"] for L in LENGTHS for s in SEEDS]
    rho = spearman(xs, ys)
    out["E1_v2_R_norm_vs_margin"] = {"spearman": rho, "n_cells": len(xs), "note": "exploratorio, celdas no independientes",
                                     "below_threshold": bool(np.isfinite(rho) and rho <= RHO_EXPL)}

    arms = ["fp32_state_accuracy_n200_32K (always: gdn, gdp_v1, gdp_v2; R and N)"]
    if out["H1_32K"]["supported"]:
        arms.append("v2_norm_cap_on_argmax_layers (cap al p99 de N en las capas de E2; margen y acierto)")
        if not out["C_positive_control"]["visible"]:
            arms.append("NOTE: control positivo no visible a 32K: la intervención en v2 es exploratoria")
    out["E0b_arms"] = arms
    out["verdict"] = "OK"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heads", required=True)
    ap.add_argument("--margins", required=True)
    ap.add_argument("--out", default="e0a32_verdict.json")
    a = ap.parse_args(argv)
    res = analyze(load_jsonl(a.heads), load_jsonl(a.margins))
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"verdict={res['verdict']} -> {a.out}")
    for p in res.get("validity_problems", [])[:10]:
        print("  ", p)


if __name__ == "__main__":
    main()
