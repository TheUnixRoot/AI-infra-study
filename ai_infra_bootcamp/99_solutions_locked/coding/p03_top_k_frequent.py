"""p03 · Top K Frequent Elements — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

from collections import Counter


def top_k_frequent(nums: list[int], k: int) -> list[int]:
    counts = Counter(nums)  # valor -> frecuencia
    # buckets[f] = valores que aparecen exactamente f veces (f <= len(nums))
    buckets: list[list[int]] = [[] for _ in range(len(nums) + 1)]
    for value, freq in counts.items():
        buckets[freq].append(value)

    result: list[int] = []
    for freq in range(len(nums), 0, -1):  # de más a menos frecuente
        for value in buckets[freq]:
            result.append(value)
            if len(result) == k:
                return result
    return result
