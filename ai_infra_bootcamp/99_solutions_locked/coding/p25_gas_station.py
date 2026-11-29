"""p25 · Gas Station (greedy) — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations


def can_complete_circuit(gas: list[int], cost: list[int]) -> int:
    total = 0  # balance de toda la vuelta: si es negativo, ninguna salida sirve
    tank = 0  # balance desde la salida candidata actual
    start = 0
    for i in range(len(gas)):
        diff = gas[i] - cost[i]
        total += diff
        tank += diff
        if tank < 0:  # ninguna estación entre start e i puede ser la salida: prueba desde i + 1
            start = i + 1
            tank = 0
    return start if total >= 0 else -1
