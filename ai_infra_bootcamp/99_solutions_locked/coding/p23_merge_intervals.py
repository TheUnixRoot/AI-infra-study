"""p23 · Merge Intervals — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations


def merge(intervals: list[list[int]]) -> list[list[int]]:
    merged: list[list[int]] = []
    for start, end in sorted(intervals):  # sorted() devuelve una lista nueva: la entrada no se reordena
        if merged and start <= merged[-1][1]:  # <= : si solo se tocan en el extremo, también se fusionan
            merged[-1][1] = max(merged[-1][1], end)  # max: el nuevo puede estar contenido en el anterior
        else:
            merged.append([start, end])  # lista nueva: no compartimos las listas internas de la entrada
    return merged
