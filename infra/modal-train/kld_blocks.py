#!/usr/bin/env python3
"""KLD por bloque y bootstrap pareado (Anexo A1) a partir de los logs de `llama-perplexity --kl-divergence`.

El log imprime, tras cada chunk n, la MEDIA ACUMULADA de cada métrica (5 decimales). Con chunks del mismo tamaño, el valor del
bloque n es  x_n = n*m_n - (n-1)*m_(n-1). El error de redondeo por bloque es <= ~n*5e-6 (<= 3e-4 con 64 chunks), muy por debajo
de las diferencias que se miden (δ = 0,005). Bootstrap por bloques de 512 tokens (= un chunk), mínimo 64 bloques (A1).

    python infra/modal-train/kld_blocks.py log_a.txt log_b.txt            # ΔKLD(a - b) pareado, IC95
    python infra/modal-train/kld_blocks.py --selftest
"""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

ROW = re.compile(r"^\s*(\d+)\s+([0-9.]+)\s+±\s+[0-9.]+\s+(-?[0-9.]+)\s+±\s+[0-9.]+\s+([0-9.]+)\s+±\s+[0-9.]+\s+([0-9.]+)\s+±\s+[0-9.]+\s+%\s+([0-9.]+)\s+±\s+[0-9.]+\s+%")
COLS = {"ppl": 2, "lnppl": 3, "kld": 4, "drms": 5, "same_top": 6}   # grupos de ROW (1 = nº de chunk)


def running_means(text: str, col: str = "kld") -> list[float]:
    out: dict[int, float] = {}
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            out[int(m.group(1))] = float(m.group(COLS[col]))
    n = len(out)
    if n == 0 or sorted(out) != list(range(1, n + 1)):
        raise ValueError("el log no trae filas de chunk consecutivas desde 1")
    return [out[i] for i in range(1, n + 1)]


def block_values(means: list[float]) -> list[float]:
    prev = 0.0
    xs = []
    for n, m in enumerate(means, start=1):
        xs.append(n * m - (n - 1) * prev)
        prev = m
    return xs


def paired_bootstrap(a: list[float], b: list[float], iters: int = 20000, seed: int = 20261221, min_blocks: int = 64) -> dict:
    if len(a) != len(b):
        raise ValueError(f"nº de bloques distinto: {len(a)} frente a {len(b)}")
    if len(a) < min_blocks:
        raise ValueError(f"A1 exige al menos {min_blocks} bloques; hay {len(a)}")
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return {"n_blocks": n, "mean_diff": sum(d) / n, "ci95": (means[int(0.025 * iters)], means[int(0.975 * iters) - 1])}


def compare(log_a: str, log_b: str, col: str = "kld") -> dict:
    return paired_bootstrap(block_values(running_means(log_a, col)), block_values(running_means(log_b, col)))


def selftest() -> int:
    # bloques conocidos -> medias acumuladas -> reconstruccion exacta (hasta el redondeo)
    xs = [0.40, 0.50, 0.45, 0.55, 0.35]
    means, s = [], 0.0
    for i, x in enumerate(xs, 1):
        s += x
        means.append(round(s / i, 5))
    got = block_values(means)
    assert all(abs(g - x) < 5 * 5e-6 * 2 for g, x in zip(got, xs)), got
    log = "chunk PPL ...\n" + "\n".join(f"   {i}   9.1 ±   1.6   0.4 ±   0.07   {m:.5f} ±   0.05   22.6 ±  2.0 %   74.1 ±  2.7 %" for i, m in enumerate(means, 1))
    assert running_means(log) == means
    r = paired_bootstrap([0.3 + 0.001 * (i % 3) for i in range(64)], [0.5 + 0.001 * (i % 5) for i in range(64)])
    assert r["ci95"][1] < 0 and abs(r["mean_diff"] + 0.2) < 0.01
    try:
        paired_bootstrap([0.1] * 10, [0.1] * 10)
        raise AssertionError("debia rechazar < 64 bloques")
    except ValueError:
        pass
    print("selftest OK")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(selftest())
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    res = compare(Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace"), Path(sys.argv[2]).read_text(encoding="utf-8", errors="replace"))
    print(f"ΔKLD(a-b) = {res['mean_diff']:+.5f}  IC95 [{res['ci95'][0]:+.5f}, {res['ci95'][1]:+.5f}]  ({res['n_blocks']} bloques)")
