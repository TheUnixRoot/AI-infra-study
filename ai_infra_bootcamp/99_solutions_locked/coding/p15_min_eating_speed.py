"""p15 · Koko Eating Bananas — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations


def _hours_needed(piles: list[int], speed: int) -> int:
    # ceil(p / speed) sin pasar por floats: (p + speed - 1) // speed
    return sum((p + speed - 1) // speed for p in piles)


def min_eating_speed(piles: list[int], h: int) -> int:
    lo, hi = 1, max(piles)  # con k = max(piles) cada montón cuesta 1 hora y len(piles) <= h: siempre sirve
    while lo < hi:
        mid = (lo + hi) // 2
        if _hours_needed(piles, mid) <= h:  # mid sirve: la respuesta es mid o algo menor
            hi = mid
        else:  # mid no basta: hace falta más velocidad
            lo = mid + 1
    return lo
