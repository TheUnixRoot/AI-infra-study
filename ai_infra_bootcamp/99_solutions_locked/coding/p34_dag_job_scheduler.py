"""p34 · Jobs en DAG: ciclos, niveles y ejecución paralela — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

import heapq


class CycleError(ValueError):
    """Hay un ciclo de dependencias. `cycle` = [a, b, ..., a]: cada job depende del siguiente."""

    def __init__(self, cycle: list[str]) -> None:
        super().__init__("ciclo de dependencias: " + " -> ".join(cycle))
        self.cycle = cycle


def _graph(deps: dict[str, list[str]]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """(preds, succs) sin duplicados, incluyendo los jobs que solo aparecen como dependencia. No muta `deps`."""
    preds: dict[str, list[str]] = {}
    for job, ds in deps.items():
        preds[job] = list(dict.fromkeys(ds))  # sin duplicados, conservando el orden
        for d in ds:
            preds.setdefault(d, [])
    succs: dict[str, list[str]] = {n: [] for n in preds}
    for job, ds in preds.items():
        for d in ds:
            succs[d].append(job)
    return preds, succs


def _find_cycle(preds: dict[str, list[str]], candidates) -> list[str]:
    """DFS iterativo (sin recursión: hay cadenas de decenas de miles de jobs) siguiendo "depende de"."""
    WHITE, GRAY, BLACK = 0, 1, 2
    color = dict.fromkeys(preds, WHITE)
    for root in candidates:
        if color[root] != WHITE:
            continue
        path = [root]
        stack = [iter(preds[root])]
        color[root] = GRAY
        while stack:
            nxt = next(stack[-1], None)
            if nxt is None:
                color[path.pop()] = BLACK
                stack.pop()
            elif color[nxt] == GRAY:  # arista hacia atrás: el ciclo es el tramo del camino desde nxt
                return path[path.index(nxt):] + [nxt]
            elif color[nxt] == WHITE:
                color[nxt] = GRAY
                path.append(nxt)
                stack.append(iter(preds[nxt]))
    raise AssertionError("no se encontró el ciclo")  # inalcanzable si hay nodos sin procesar en Kahn


def _levels(preds: dict[str, list[str]], succs: dict[str, list[str]]) -> list[list[str]]:
    indeg = {n: len(p) for n, p in preds.items()}
    level = sorted(n for n, d in indeg.items() if d == 0)
    out: list[list[str]] = []
    seen = 0
    while level:
        out.append(level)
        seen += len(level)
        nxt = []
        for n in level:
            for s in succs[n]:
                indeg[s] -= 1
                if indeg[s] == 0:
                    nxt.append(s)
        level = sorted(nxt)
    if seen < len(preds):
        raise CycleError(_find_cycle(preds, sorted(n for n, d in indeg.items() if d > 0)))
    return out


def levels(deps: dict[str, list[str]]) -> list[list[str]]:
    return _levels(*_graph(deps))


def schedule(durations: dict[str, int], deps: dict[str, list[str]], workers: int) -> tuple[int, dict[str, int]]:
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers debe ser un entero >= 1")
    for job, d in durations.items():
        if isinstance(d, bool) or not isinstance(d, int) or d < 1:
            raise ValueError(f"duración inválida para {job!r}: {d!r}")
    preds, succs = _graph(deps)
    unknown = sorted(set(preds) - set(durations))
    if unknown:
        raise ValueError(f"jobs sin duración: {unknown}")
    for job in durations:
        preds.setdefault(job, [])
        succs.setdefault(job, [])
    order = [n for lvl in _levels(preds, succs) for n in lvl]  # lanza CycleError

    # prioridad = camino crítico desde el job hasta el final (bottom level), en orden topológico inverso
    rank: dict[str, int] = {}
    for n in reversed(order):
        rank[n] = durations[n] + max((rank[s] for s in succs[n]), default=0)

    indeg = {n: len(p) for n, p in preds.items()}
    ready = [(-rank[n], n) for n in durations if indeg[n] == 0]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []  # (fin, job)
    start: dict[str, int] = {}
    free, t, makespan = workers, 0, 0
    while True:
        while ready and free:
            _, n = heapq.heappop(ready)
            start[n] = t
            heapq.heappush(running, (t + durations[n], n))
            free -= 1
        if not running:
            break
        t = running[0][0]
        while running and running[0][0] == t:  # se liberan TODOS los que acaban en t antes de elegir
            _, n = heapq.heappop(running)
            free += 1
            makespan = t
            for s in succs[n]:
                indeg[s] -= 1
                if indeg[s] == 0:
                    heapq.heappush(ready, (-rank[s], s))
    return makespan, start
