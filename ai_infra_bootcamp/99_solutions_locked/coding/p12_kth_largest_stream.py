"""p12 · Kth Largest Element in a Stream — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

import heapq


class KthLargest:
    def __init__(self, k: int, nums: list[int]) -> None:
        self._k = k
        self._heap = list(nums)  # min-heap con los k mayores vistos; copia para no tocar la lista del llamador
        heapq.heapify(self._heap)
        while len(self._heap) > k:
            heapq.heappop(self._heap)  # descarta los más pequeños: nunca serán el k-ésimo mayor

    def add(self, val: int) -> int:
        if len(self._heap) < self._k:  # aún no hay k elementos (solo ocurre justo al inicio)
            heapq.heappush(self._heap, val)
        elif val > self._heap[0]:  # supera al k-ésimo actual: entra, y sale el que era el k-ésimo
            heapq.heapreplace(self._heap, val)
        return self._heap[0]  # la raíz del min-heap es el k-ésimo mayor
