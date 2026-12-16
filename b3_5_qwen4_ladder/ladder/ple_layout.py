"""Unidades de la tabla PLE (n-gram hash embedding) de Qwen4.

`B_c` es SIEMPRE la base POR CABEZA (`ngram_vocab_size_base`): `head_layout(base)` de
`b3_4_qwen4_9b_surgery/scripts/extract_ple_v2.py` crea 16 primos consecutivos >= base, así que la tabla tiene ~16·base filas.
b3_4 usó base 74.000 → 1.185.514 filas (1.185.792 con relleno a 512) ≈ 0,30 GB en BF16. El teacher usa base 10.000.000.

Este módulo replica `head_layout` para no importar `extract_ple_v2.py` (ese script reescribe HF_HOME/TMP al importarse);
`tests/test_b3_5_ladder.py` comprueba que ambas implementaciones coinciden.
"""
from __future__ import annotations

N_HEADS = 16
HEAD_DIM = 128
BYTES_BF16 = 2
DIVISOR = 512                      # relleno de filas usado por extract_ple_v2.py
TEACHER_BASE = 10_000_000
B3_4_BASE = 74_000
SWEEP_BASES = (74_000, 250_000, 500_000, 1_000_000, 1_500_000)
SWEEP_TAUS = (1, 2, 3)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:                 # Miller-Rabin determinista para n < 3,3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def head_layout(base: int, n_heads: int = N_HEADS) -> tuple[list[int], list[int], int]:
    """(primos por cabeza, offsets, filas totales sin relleno). Misma definición que extract_ple_v2.head_layout."""
    if base < 2:
        raise ValueError("base por cabeza debe ser >= 2")
    primes, offs, acc, p = [], [], 0, base - 1
    for _ in range(n_heads):
        p += 1
        while not is_prime(p):
            p += 1
        primes.append(p)
        offs.append(acc)
        acc += p
    return primes, offs, acc


def table_size(base: int) -> dict:
    """Filas y tamaño BF16 de la tabla compacta para una base por cabeza."""
    _, _, raw = head_layout(base)
    padded = -(-raw // DIVISOR) * DIVISOR
    gb = padded * HEAD_DIM * BYTES_BF16 / 1e9
    return {"base_per_head": base, "rows_raw": raw, "rows_padded": padded, "bf16_gb": round(gb, 3)}


def sweep_table() -> list[dict]:
    return [table_size(b) for b in SWEEP_BASES]


if __name__ == "__main__":
    print(f"{'base/cabeza':>12} {'filas':>12} {'GB BF16':>8}")
    for r in sweep_table():
        print(f"{r['base_per_head']:>12,} {r['rows_padded']:>12,} {r['bf16_gb']:>8.3f}")
