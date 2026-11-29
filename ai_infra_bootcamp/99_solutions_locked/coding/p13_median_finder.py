"""p13 · Find Median from Data Stream — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

import heapq


class MedianFinder:
    def __init__(self) -> None:
        # Dos heaps: `_low` guarda la mitad inferior (max-heap simulado con negativos) y `_high` la superior (min-heap).
        # Invariantes: todo elemento de _low <= todo elemento de _high, y len(_low) == len(_high) o len(_high) + 1.
        self._low: list[float] = []
        self._high: list[float] = []

    def add_num(self, num: int | float) -> None:
        # Pasar por _low y devolver su máximo a _high mantiene el orden entre mitades sin comparar a mano.
        heapq.heappush(self._low, -num)
        heapq.heappush(self._high, -heapq.heappop(self._low))
        if len(self._high) > len(self._low):  # rebalancea: _low nunca tiene menos que _high
            heapq.heappush(self._low, -heapq.heappop(self._high))

    def find_median(self) -> float:
        if len(self._low) > len(self._high):  # cantidad impar: la cima de _low es el elemento central
            return float(-self._low[0])
        return (-self._low[0] + self._high[0]) / 2  # cantidad par: media de las dos cimas
