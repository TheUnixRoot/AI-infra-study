"""p02 · Group Anagrams — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

from collections import defaultdict


def group_anagrams(strs: list[str]) -> list[list[str]]:
    groups: defaultdict[str, list[str]] = defaultdict(list)
    for word in strs:
        # Firma canónica: las letras ordenadas. Dos palabras son anagramas <=> misma firma.
        groups["".join(sorted(word))].append(word)
    return list(groups.values())
