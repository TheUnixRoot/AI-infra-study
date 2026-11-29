"""p33 · Merge de K streams de logs — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

import heapq
from typing import Any, Callable, Iterable, Iterator

_END = object()  # centinela de "stream agotado" (los registros pueden ser cualquier cosa, incluido None)


class UnsortedStreamError(ValueError):
    """Un stream no estaba ordenado (solo con `check_sorted=True`). `stream_index` es el índice del stream."""

    def __init__(self, stream_index: int) -> None:
        super().__init__(f"el stream {stream_index} no está ordenado")
        self.stream_index = stream_index


def _timestamp(record: Any) -> Any:
    return record[0]


def merge_logs(
    *streams: Iterable[Any],
    key: Callable[[Any], Any] | None = None,
    check_sorted: bool = False,
) -> Iterator[Any]:
    """K-way merge perezoso con un min-heap de, como mucho, un registro por stream.

    Entradas del heap: `(clave, índice_de_stream, registro)`. El índice es único por stream, así que el
    desempate lo decide siempre antes de que Python intente comparar los registros (que pueden no ser
    comparables) y garantiza la estabilidad por índice de stream.
    Al ser un generador, no se lee ni se llama a `iter()` nada hasta el primer `next()`.
    """
    keyf = key if key is not None else _timestamp
    iterators = [iter(s) for s in streams]
    heap: list[tuple[Any, int, Any]] = []
    for i, it in enumerate(iterators):
        first = next(it, _END)
        if first is not _END:
            heap.append((keyf(first), i, first))
    heapq.heapify(heap)

    while heap:
        k, i, record = heap[0]
        yield record
        # Se avanza el stream DESPUÉS de emitir: si el consumidor para aquí, no hemos leído de más.
        nxt = next(iterators[i], _END)
        if nxt is _END:
            heapq.heappop(heap)
        else:
            nk = keyf(nxt)
            if check_sorted and nk < k:
                raise UnsortedStreamError(i)
            heapq.heapreplace(heap, (nk, i, nxt))  # un solo sift en vez de pop + push
