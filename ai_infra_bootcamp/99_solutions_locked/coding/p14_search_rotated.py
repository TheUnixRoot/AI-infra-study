"""p14 · Search in Rotated Sorted Array — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations


def search(nums: list[int], target: int) -> int:
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[lo] <= nums[mid]:  # la mitad izquierda [lo..mid] está ordenada
            if nums[lo] <= target < nums[mid]:  # target cae dentro de ese tramo ordenado
                hi = mid - 1
            else:
                lo = mid + 1
        else:  # entonces la mitad derecha [mid..hi] está ordenada
            if nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
    return -1
