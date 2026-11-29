"""p24 · Meeting Rooms II (mínimo de salas / GPUs) — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

import heapq


def min_gpus(bookings: list[list[int]]) -> int:
    ends: list[int] = []  # min-heap con el fin de las reservas que ocupan una GPU ahora mismo
    for start, end in sorted(bookings):  # copia ordenada por inicio: no muta la entrada
        if ends and ends[0] <= start:  # la GPU que antes queda libre ya lo está: se reutiliza
            heapq.heapreplace(ends, end)
        else:
            heapq.heappush(ends, end)
    return len(ends)
