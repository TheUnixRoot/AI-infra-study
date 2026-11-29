"""p01 · Two Sum — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations


def two_sum(nums: list[int], target: int) -> list[int]:
    seen: dict[int, int] = {}  # valor -> índice
    for j, x in enumerate(nums):
        i = seen.get(target - x)
        if i is not None:
            return [i, j]
        seen[x] = j
    raise ValueError("sin solución")
