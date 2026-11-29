"""p04 · Product of Array Except Self — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations


def product_except_self(nums: list[int]) -> list[int]:
    n = len(nums)
    answer = [1] * n

    # Pasada 1: answer[i] = producto de todo lo que hay a la izquierda de i.
    prefix = 1
    for i in range(n):
        answer[i] = prefix
        prefix *= nums[i]

    # Pasada 2: multiplica por el producto de todo lo que hay a la derecha de i.
    suffix = 1
    for i in range(n - 1, -1, -1):
        answer[i] *= suffix
        suffix *= nums[i]

    return answer
