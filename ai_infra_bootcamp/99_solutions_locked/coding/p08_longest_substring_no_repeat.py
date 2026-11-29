"""p08 · Longest Substring Without Repeating Characters — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations


def length_of_longest_substring(s: str) -> int:
    last_seen: dict[str, int] = {}  # carácter -> índice de su última aparición
    start = 0  # inicio de la ventana actual (sin repetidos): s[start..i]
    best = 0
    for i, ch in enumerate(s):
        j = last_seen.get(ch)
        if j is not None and j >= start:  # el repetido está DENTRO de la ventana: saltar justo detrás
            start = j + 1
        last_seen[ch] = i
        best = max(best, i - start + 1)
    return best
