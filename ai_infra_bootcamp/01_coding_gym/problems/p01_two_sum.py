"""p01 · Two Sum

## Enunciado
Dado un array de enteros `nums` y un entero `target`, devuelve los **índices** `[i, j]` (con `i < j`)
de los dos números que suman `target`. Garantizado: existe exactamente una solución y no puedes usar
el mismo elemento dos veces.

## Ejemplos
- `two_sum([2, 7, 11, 15], 9)` → `[0, 1]`
- `two_sum([3, 2, 4], 6)` → `[1, 2]`
- `two_sum([3, 3], 6)` → `[0, 1]`

## Restricciones
- `2 <= len(nums) <= 100_000`, valores entre `-10^9` y `10^9` (pueden repetirse y ser negativos).

## Complejidad esperada
Tiempo **O(n)**, memoria **O(n)**. Una solución O(n²) pasa los casos pequeños pero falla el test de rendimiento.
"""
from __future__ import annotations


def two_sum(nums: list[int], target: int) -> list[int]:
    raise NotImplementedError
