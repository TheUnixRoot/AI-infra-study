"""p37 · Dominant Resource Fairness (solución de referencia)."""
from __future__ import annotations

import heapq
from math import lcm


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def drf_allocate(
    capacity: dict[str, int],
    demands: dict[str, dict[str, int]],
    max_tasks: dict[str, int] | None = None,
    weights: dict[str, int] | None = None,
) -> dict[str, int]:
    max_tasks = max_tasks or {}
    weights = weights or {}
    for r, c in capacity.items():
        if not _is_int(c) or c <= 0:
            raise ValueError(f"capacidad no válida para {r!r}: {c!r}")
    for team, d in demands.items():
        for r, v in d.items():
            if r not in capacity:
                raise ValueError(f"{team!r} pide un recurso desconocido: {r!r}")
            if not _is_int(v) or v < 0:
                raise ValueError(f"demanda no válida de {team!r} en {r!r}: {v!r}")
        if not any(d.values()):
            raise ValueError(f"la demanda de {team!r} es toda cero")
    for name, table, minimum in (("max_tasks", max_tasks, 0), ("weights", weights, 1)):
        for team, v in table.items():
            if team not in demands:
                raise ValueError(f"{name} de un equipo desconocido: {team!r}")
            if not _is_int(v) or v < minimum:
                raise ValueError(f"{name}[{team!r}] no válido: {v!r}")

    # Cuotas exactas con enteros: con P = mcm(capacidades) y W = mcm(pesos),
    # cuota_dominante(k tareas) * P * W = k * max_r(d_r * P / C_r) * (W / w)  -> entero.
    P = lcm(*capacity.values()) if capacity else 1
    W = lcm(*(weights.get(t, 1) for t in demands)) if demands else 1
    step = {}
    for team, d in demands.items():
        dom = max(v * (P // capacity[r]) for r, v in d.items())
        step[team] = dom * (W // weights.get(team, 1))

    free = dict(capacity)
    alloc = {team: 0 for team in demands}
    heap = [(0, team) for team in demands if max_tasks.get(team, -1) != 0]
    heapq.heapify(heap)
    while heap:
        share, team = heapq.heappop(heap)
        d = demands[team]
        if any(free[r] < v for r, v in d.items()):
            continue  # no cabe y ya no cabrá: deja de ser candidato
        for r, v in d.items():
            free[r] -= v
        alloc[team] += 1
        if alloc[team] != max_tasks.get(team, -1):
            heapq.heappush(heap, (share + step[team], team))
    return alloc
