"""Estadística pareada para los gates (cambio 5): McNemar exacto por benchmark y bootstrap pareado estratificado del macro-QA.

Macro-QA = media con el mismo peso de la exactitud (o pass@1) de cada benchmark, en puntos porcentuales.
Comparar A frente a B exige los MISMOS ítems en el mismo orden en ambos (`a[bench][i]` y `b[bench][i]` son el ítem i).
"""
from __future__ import annotations

from math import comb

import numpy as np


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b: aciertos 0/1 por ítem. p-valor bilateral exacto (binomial sobre los pares discordantes)."""
    a = np.asarray(a).astype(bool)
    b = np.asarray(b).astype(bool)
    if a.shape != b.shape:
        raise ValueError("a y b deben tener los mismos ítems")
    n01 = int((~a & b).sum())          # A falla, B acierta
    n10 = int((a & ~b).sum())          # A acierta, B falla
    n = n01 + n10
    if n == 0:
        return {"n01": 0, "n10": 0, "p": 1.0}
    k = min(n01, n10)
    p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"n01": n01, "n10": n10, "p": p}


def macro(scores: dict[str, np.ndarray]) -> float:
    return 100.0 * float(np.mean([np.mean(v) for v in scores.values()]))


def paired_bootstrap_macro(a: dict[str, np.ndarray], b: dict[str, np.ndarray], resamples: int = 10_000,
                           ci: float = 0.95, seed: int = 1234) -> dict:
    """Δ = macro(A) − macro(B) en puntos, con IC por bootstrap pareado estratificado por benchmark."""
    if set(a) != set(b):
        raise ValueError("A y B deben cubrir los mismos benchmarks")
    rng = np.random.default_rng(seed)
    benches = sorted(a)
    diffs = []
    for name in benches:
        x, y = np.asarray(a[name], dtype=np.float64), np.asarray(b[name], dtype=np.float64)
        if x.shape != y.shape or x.ndim != 1 or x.size == 0:
            raise ValueError(f"{name}: ítems no pareados")
        diffs.append(x - y)
    point = 100.0 * float(np.mean([d.mean() for d in diffs]))
    boot = np.zeros(resamples)
    for d in diffs:
        idx = rng.integers(0, d.size, size=(resamples, d.size))
        boot += d[idx].mean(axis=1)
    boot = 100.0 * boot / len(diffs)
    lo, hi = np.quantile(boot, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"delta": point, "ci_low": float(lo), "ci_high": float(hi), "resamples": resamples, "ci": ci,
            "benchmarks": benches}


def binomial_se_pct(p: float, n: int) -> float:
    """Error estándar binomial en puntos (p. ej. GPQA-diamond: n=198 → 2,5–3,5 puntos)."""
    return 100.0 * float(np.sqrt(p * (1 - p) / n))
