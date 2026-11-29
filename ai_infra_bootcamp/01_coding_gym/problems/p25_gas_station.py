"""p25 · Gas Station (greedy)

## Enunciado
Hay `n` estaciones en un **circuito** (anillo), numeradas `0 .. n-1`. En la estación `i` cargas `gas[i]` unidades de combustible y
para ir de la estación `i` a la siguiente (`(i + 1) % n`) gastas `cost[i]`. Empiezas con el depósito **vacío** (capacidad ilimitada)
en la estación que elijas.

Devuelve el **índice de la estación de salida** desde la que puedes dar la vuelta completa (volver a la estación de partida)
sin que el depósito sea nunca negativo, o `-1` si no existe. Llegar a una estación con el depósito exactamente a `0` está permitido.

Garantía: si existe solución, es **única**.

(La misma idea aparece al buscar el punto de arranque de un recorrido circular con presupuesto: p. ej. un token de energía o de cuota que
pasa por un anillo de nodos que aportan y consumen.)

## Ejemplos
- `can_complete_circuit([1, 2, 3, 4, 5], [3, 4, 5, 1, 2])` → `3`
  (desde 3: depósito 4-1=3 → +5-2=6 → +1-3=4 → +2-4=2 → +3-5=0, vuelta completa)
- `can_complete_circuit([2, 3, 4], [3, 4, 3])` → `-1`
- `can_complete_circuit([5], [4])` → `0`
- `can_complete_circuit([3, 1, 1], [1, 2, 2])` → `0` (se vuelve con el depósito exactamente a 0)

## Restricciones
- `1 <= n == len(gas) == len(cost) <= 500_000`.
- `0 <= gas[i], cost[i] <= 10^4`.
- No modifiques `gas` ni `cost`.

## Complejidad esperada
Tiempo **O(n)** y memoria **O(1)** adicional. Simular la vuelta desde cada estación (O(n²)) pasa los casos pequeños pero falla
el test de rendimiento.
"""
from __future__ import annotations


def can_complete_circuit(gas: list[int], cost: list[int]) -> int:
    raise NotImplementedError
