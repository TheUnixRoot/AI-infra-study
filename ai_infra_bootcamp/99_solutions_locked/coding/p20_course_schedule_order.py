"""p20 · Course Schedule II (Topological Sort) — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

from collections import deque


def find_order(num_courses: int, prerequisites: list[list[int]]) -> list[int]:
    # Algoritmo de Kahn: se ejecutan primero las tareas sin dependencias pendientes.
    dependents: list[list[int]] = [[] for _ in range(num_courses)]  # b -> tareas que esperan a b
    pending = [0] * num_courses  # nº de prerrequisitos aún sin cumplir (un par repetido cuenta dos veces, y se resta dos veces)
    for a, b in prerequisites:
        dependents[b].append(a)
        pending[a] += 1

    ready = deque(i for i in range(num_courses) if pending[i] == 0)
    order: list[int] = []
    while ready:
        b = ready.popleft()  # deque: popleft es O(1) (list.pop(0) sería O(n))
        order.append(b)
        for a in dependents[b]:
            pending[a] -= 1
            if pending[a] == 0:
                ready.append(a)

    # Si quedan tareas sin ordenar, forman (o dependen de) un ciclo.
    return order if len(order) == num_courses else []
