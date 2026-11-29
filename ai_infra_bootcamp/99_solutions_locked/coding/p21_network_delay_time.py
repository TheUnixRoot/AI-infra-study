"""p21 · Network Delay Time (Dijkstra) — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

import heapq
from math import inf


def network_delay_time(times: list[list[int]], n: int, k: int) -> int:
    graph: list[list[tuple[int, int]]] = [[] for _ in range(n + 1)]  # nodos 1..n; el índice 0 no se usa
    for u, v, w in times:
        graph[u].append((v, w))

    dist = [inf] * (n + 1)
    dist[k] = 0
    heap = [(0, k)]  # (distancia conocida, nodo)
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:  # entrada obsoleta: ya encontramos un camino mejor a u
            continue
        for v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))

    worst = max(dist[1:])  # la señal llega a todos cuando llega al último
    return -1 if worst == inf else worst
