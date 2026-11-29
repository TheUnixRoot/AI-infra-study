"""p11 · Daily Temperatures — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations


def daily_temperatures(temperatures: list[int]) -> list[int]:
    answer = [0] * len(temperatures)
    pending: list[int] = []  # índices de días aún sin día más cálido; sus temperaturas no aumentan de abajo arriba
    for i, temp in enumerate(temperatures):
        # el día i es el primero más cálido para todos los pendientes más fríos que él
        while pending and temperatures[pending[-1]] < temp:
            j = pending.pop()
            answer[j] = i - j
        pending.append(i)
    return answer
