"""p05 · Longest Consecutive Sequence — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations


def longest_consecutive(nums: list[int]) -> int:
    values = set(nums)  # quita duplicados y da pertenencia en O(1)
    best = 0
    for x in values:
        if x - 1 in values:  # x no es el inicio de una secuencia: ya se contará desde su inicio
            continue
        end = x + 1
        while end in values:
            end += 1
        best = max(best, end - x)
    return best
