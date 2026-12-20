#!/usr/bin/env python3
"""Calibración de ruido de la KLD (Anexo A: δ y tamaño de muestra). Solo stdlib, offline: lee logs de `llama-perplexity --kl-divergence`.

    # 1) por candidato (ruido de su KLD media)
    python playbook/calibrate_noise.py log_q4.txt
    # 2) pareado: dos candidatos sobre los MISMOS chunks (ruido de la diferencia; es lo que acota δ)
    python playbook/calibrate_noise.py log_a.txt log_b.txt

El log de llama.cpp imprime, por chunk, la media ACUMULADA de KLD; aquí se recupera la KLD de cada chunk (todos tienen los mismos tokens):
x_k = k·m_k − (k−1)·m_(k−1). No ejecuta modelos ni inventa cifras: sin logs reales no hay salida.
"""
from __future__ import annotations

import random
import re
import statistics as st
import sys

ROW = re.compile(r"^\s*(\d+)\s+[\d.]+\s*±\s*[\d.]+\s+-?[\d.]+\s*±\s*[\d.]+\s+([\d.]+)\s*±\s*[\d.]+")


def chunk_klds(text: str) -> list[float]:
    cum = {}
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            cum[int(m.group(1))] = float(m.group(2))
    ks = sorted(cum)
    if not ks or ks != list(range(1, len(ks) + 1)):
        raise SystemExit("no se encontró la tabla por chunk de llama-perplexity (¿falta --kl-divergence?)")
    return [k * cum[k] - (k - 1) * (cum[k - 1] if k > 1 else 0.0) for k in ks]


def boot_se(xs: list[float], reps: int = 2000, seed: int = 0) -> float:
    rng = random.Random(seed)
    n = len(xs)
    means = [sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps)]
    return st.pstdev(means)


def main(argv: list[str]) -> int:
    if len(argv) not in (1, 2):
        print(__doc__)
        return 2
    xs = [chunk_klds(open(p, encoding="utf-8", errors="replace").read()) for p in argv]
    n = len(xs[0])
    if len(xs) == 2:
        if len(xs[1]) != n:
            raise SystemExit("los dos logs deben tener el mismo número de chunks")
        d = [a - b for a, b in zip(*xs)]
        se = boot_se(d)
        print(f"chunks={n}  Δ KLD media={sum(d) / n:+.5f}  SE bootstrap (pareado)={se:.5f}  IC95 ±{1.96 * se:.5f}")
        print(f"→ δ_KLD no debería ser menor que {1.96 * se:.5f} con esta muestra (más chunks lo reducen ~1/√n)")
    else:
        x = xs[0]
        se = boot_se(x)
        print(f"chunks={n}  KLD media={sum(x) / n:.5f}  SE bootstrap={se:.5f}  IC95 ±{1.96 * se:.5f}")
    if n < 64:
        print(f"AVISO: {n} chunks < 64 (mínimo del Anexo A): el ruido está subestimado o es inestable")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
