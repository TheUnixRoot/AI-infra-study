"""p22 · Word Ladder (BFS) — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

from collections import defaultdict, deque


def ladder_length(begin_word: str, end_word: str, word_list: list[str]) -> int:
    words = set(word_list)
    if end_word not in words:
        return 0

    # Cubos por patrón: "hot" -> "*ot", "h*t", "ho*". Dos palabras son vecinas si comparten algún patrón.
    n = len(begin_word)
    buckets: defaultdict[str, list[str]] = defaultdict(list)
    for w in words:
        for i in range(n):
            buckets[w[:i] + "*" + w[i + 1:]].append(w)

    queue = deque([(begin_word, 1)])
    seen = {begin_word}
    while queue:
        word, steps = queue.popleft()
        if word == end_word:
            return steps
        for i in range(n):
            # pop: un cubo ya expandido no hace falta volver a recorrerlo (sus palabras ya están en `seen`)
            for nxt in buckets.pop(word[:i] + "*" + word[i + 1:], ()):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, steps + 1))
    return 0
