"""Métricas automáticas del protocolo ESCRITURA (cambio 8): distinct-n y tasa de repetición de n-gramas."""
from __future__ import annotations

import re
from collections import Counter

_tok = re.compile(r"\w+", re.UNICODE)


def tokens(text: str) -> list[str]:
    return _tok.findall(text.lower())


def ngrams(toks: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]


def distinct_n(texts: list[str], n: int) -> float:
    """Proporción de n-gramas distintos sobre el total, agregada sobre todas las respuestas."""
    allg = [g for t in texts for g in ngrams(tokens(t), n)]
    return len(set(allg)) / len(allg) if allg else 0.0


def repetition_rate(text: str, n: int = 4) -> float:
    """Fracción de n-gramas que repiten uno anterior dentro de la misma respuesta (bucles de generación)."""
    g = ngrams(tokens(text), n)
    if not g:
        return 0.0
    c = Counter(g)
    return sum(v - 1 for v in c.values()) / len(g)
