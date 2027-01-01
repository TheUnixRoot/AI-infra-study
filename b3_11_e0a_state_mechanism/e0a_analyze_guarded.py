#!/usr/bin/env python3
"""B3.11 · E0a: análisis congelado con la guarda de cabezas «muertas» (desviación posterior a los datos, DEVIATIONS.md).

Causa: `e0a_run.records` guarda `norm_trace` redondeado a 5 decimales absolutos, así que una cabeza con ||S||_F < 5e-6 queda
en 0.0 y `e0a_analyze.analyze` divide por cero (ZeroDivisionError) al formar R/N a 24K o el crecimiento 16K -> 24K.

Regla (neutral, no depende de hacia dónde mueva el resultado): se excluyen de TODO el análisis las cabezas cuyo denominador
(mediana sobre secuencias de `late_norm` en N@24K o en R@16K, o del máximo en N@24K) es 0 tras el redondeo. El analizador
congelado se ejecuta SIN cambios sobre el resto. Además se informa:
  * `guard.excluded`: qué cabezas salen, por modelo, con sus magnitudes (descriptivo);
  * `guard.sensitivity`: las medianas de R/N y del crecimiento si esas cabezas cuentan como +inf o como 0 (peor y mejor
    caso para los umbrales), y si alguna decisión pre-registrada cambiaría en ese caso;
  * `descriptive_layer_norm_max`: max_capa sqrt(sum_cabezas max||S_h||^2) por modelo, relleno y longitud (aprox. a la
    `state_norm_max` de la Fase 1, cuya definición exacta no está verificada; solo orientativo).
Uso: python e0a_analyze_guarded.py --heads artifacts/e0a_heads.jsonl --margins artifacts/e0a_margins.jsonl --out artifacts/e0a_verdict.json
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
import e0a_analyze as E  # noqa: E402  (congelado en e0a-prereg; no se modifica)

DEVIATION = "DEVIATIONS.md 2026-12-31: guarda de cabezas con norma 0 tras redondeo (posterior a los datos)"


def dead_heads(tab):
    """{(model, layer, head)} con algún denominador nulo."""
    dead = set()
    for k, d in tab.items():
        dens = (d.get(("late", "N", E.L_MAX)), d.get(("late", "R", E.L_MID)), d.get(("maxnorm", "N", E.L_MAX)))
        if any(x is not None and x == 0.0 for x in dens):
            dead.add(k)
    return dead


def _median_with(vals, extra, fill):
    return float(np.median(np.concatenate([vals, np.full(extra, fill)]))) if len(vals) + extra else float("nan")


def sensitivity(tab, dead):
    out = {}
    for m in E.MODELS:
        alive = [d for k, d in tab.items() if k[0] == m and k not in dead]
        n_dead = sum(1 for k in dead if k[0] == m)
        rn = np.array([d[("late", "R", E.L_MAX)] / d[("late", "N", E.L_MAX)] for d in alive])
        gr = np.array([d[("late", "R", E.L_MAX)] / d[("late", "R", E.L_MID)] for d in alive])
        out[m] = {"n_dead": n_dead,
                  "median_ratio_RN_24K": {"excluded": float(np.median(rn)) if len(rn) else float("nan"),
                                          "dead_as_+inf": _median_with(rn, n_dead, np.inf),
                                          "dead_as_0": _median_with(rn, n_dead, 0.0)},
                  "median_growth_16K_24K": {"excluded": float(np.median(gr)) if len(gr) else float("nan"),
                                            "dead_as_+inf": _median_with(gr, n_dead, np.inf),
                                            "dead_as_0": _median_with(gr, n_dead, 0.0)}}
    # ¿Cambiaría alguna regla que solo depende de medianas? (M2/M3 exigen además la regresión, que ya excluye no finitos.)
    flips = []
    for m in E.MODELS:
        for case in ("dead_as_+inf", "dead_as_0"):
            r_ex, r_c = out[m]["median_ratio_RN_24K"]["excluded"], out[m]["median_ratio_RN_24K"][case]
            g_ex, g_c = out[m]["median_growth_16K_24K"]["excluded"], out[m]["median_growth_16K_24K"][case]
            if (r_ex >= E.RATIO_RN_MIN) != (r_c >= E.RATIO_RN_MIN):
                flips.append(f"{m}: R/N >= {E.RATIO_RN_MIN} cambia con {case}")
            if (g_ex >= E.GROWTH_MIN) != (g_c >= E.GROWTH_MIN) or (g_ex <= E.PLATEAU_MAX) != (g_c <= E.PLATEAU_MAX):
                flips.append(f"{m}: umbral de crecimiento/meseta cambia con {case}")
    v2, gdn = out["gdp_v2"]["median_ratio_RN_24K"], out["gdn"]["median_ratio_RN_24K"]
    for case in ("dead_as_+inf", "dead_as_0"):
        a = v2["excluded"] >= E.RATIO_RN_MIN and v2["excluded"] >= E.RATIO_VS_GDN * gdn["excluded"]
        b = v2[case] >= E.RATIO_RN_MIN and v2[case] >= E.RATIO_VS_GDN * gdn[case]
        if a != b:
            flips.append(f"anomaly_reproduced_le_24K cambia con {case}")
    return out, flips


def layer_norm_max(records):
    acc = defaultdict(float)   # (model, filler, length, seq, layer) -> sum_h max^2
    for r in records:
        acc[(r["model"], r["filler"], r["length"], r["seq"], r["layer"])] += max(r["norm_trace"]) ** 2
    best = defaultdict(list)   # (model, filler, length) -> [max over layers, per seq]
    per_seq = defaultdict(float)
    for (m, f, L, s, _layer), v in acc.items():
        per_seq[(m, f, L, s)] = max(per_seq[(m, f, L, s)], math.sqrt(v))
    for (m, f, L, _s), v in per_seq.items():
        best[(m, f, L)].append(v)
    return {f"{m}/{f}/{L}": {"median_over_seqs": float(np.median(v)), "max_over_seqs": float(np.max(v))}
            for (m, f, L), v in sorted(best.items())}


def run(records, margins=None):
    tab = E.head_table(records)
    dead = dead_heads(tab)
    kept = [r for r in records if (r["model"], r["layer"], r["head"]) not in dead]
    out = E.analyze(kept, margins)
    sens, flips = sensitivity(tab, dead)
    out["guard"] = {
        "deviation": DEVIATION,
        "rule": "excluir cabezas con late_norm N@24K, late_norm R@16K o max N@24K == 0 tras round(x, 5)",
        "excluded": [{"model": k[0], "layer": k[1], "head": k[2],
                      "late_R_24K": tab[k].get(("late", "R", E.L_MAX)), "late_N_24K": tab[k].get(("late", "N", E.L_MAX)),
                      "late_R_16K": tab[k].get(("late", "R", E.L_MID)),
                      "alpha_mean_N_24K": tab[k].get(("alpha_mean", "N", E.L_MAX)),
                      "v_norm_mean_N_24K": tab[k].get(("v_norm_mean", "N", E.L_MAX))} for k in sorted(dead)],
        "sensitivity": sens,
        "decision_flips": flips,
        "robust": not flips,
    }
    out["descriptive_layer_norm_max"] = layer_norm_max(records)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heads", required=True)
    ap.add_argument("--margins")
    ap.add_argument("--out", default="e0a_verdict.json")
    a = ap.parse_args(argv)
    res = run(E.load_jsonl(a.heads), E.load_jsonl(a.margins) if a.margins else None)
    Path(a.out).write_text(json.dumps(res, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    g = res["guard"]
    print(f"verdict={res['verdict']}  excluidas={len(g['excluded'])}  robusto={g['robust']}  -> {a.out}")
    for f in g["decision_flips"]:
        print("  CAMBIA:", f)


if __name__ == "__main__":
    main()
