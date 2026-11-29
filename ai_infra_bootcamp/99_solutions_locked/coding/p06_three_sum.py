"""p06 · 3Sum — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations


def three_sum(nums: list[int]) -> list[list[int]]:
    nums = sorted(nums)  # copia ordenada: no tocamos la entrada
    n = len(nums)
    result: list[list[int]] = []

    for i in range(n - 2):
        a = nums[i]
        if a > 0:  # con el menor ya positivo, ninguna suma puede dar 0
            break
        if i > 0 and a == nums[i - 1]:  # mismo primer valor que antes: tripletas ya generadas
            continue
        lo, hi = i + 1, n - 1
        while lo < hi:
            total = a + nums[lo] + nums[hi]
            if total < 0:
                lo += 1
            elif total > 0:
                hi -= 1
            else:
                result.append([a, nums[lo], nums[hi]])
                lo += 1
                hi -= 1
                # saltar valores repetidos en ambos extremos para no repetir la tripleta
                while lo < hi and nums[lo] == nums[lo - 1]:
                    lo += 1
                while lo < hi and nums[hi] == nums[hi + 1]:
                    hi -= 1
    return result
