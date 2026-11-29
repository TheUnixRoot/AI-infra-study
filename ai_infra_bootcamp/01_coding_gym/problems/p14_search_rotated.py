"""p14 · Search in Rotated Sorted Array

## Enunciado
Un array `nums` de enteros **distintos** estaba ordenado de forma ascendente y después se **rotó** un número
desconocido de posiciones hacia la izquierda (rotar 0 posiciones lo deja igual). Por ejemplo, `[0, 1, 2, 4, 5, 6, 7]`
rotado 4 posiciones es `[4, 5, 6, 7, 0, 1, 2]`.

Dado `nums` (ya rotado) y un entero `target`, devuelve el **índice** de `target` en `nums`, o `-1` si no está.
No modifiques `nums`.

## Ejemplos
- `search([4, 5, 6, 7, 0, 1, 2], 0)` → `4`
- `search([4, 5, 6, 7, 0, 1, 2], 3)` → `-1`
- `search([1, 2, 3, 4], 3)` → `2` (rotación de 0 posiciones)
- `search([3, 1], 1)` → `1`
- `search([1], 0)` → `-1`
- `search([], 5)` → `-1`

## Restricciones
- `0 <= len(nums) <= 2_000_000`; todos los valores son distintos (enteros entre `-10^9` y `10^9`).
- `target` es un entero cualquiera (esté o no en el array).

## Complejidad esperada
Tiempo **O(log n)**, memoria **O(1)**. Una búsqueda lineal (`nums.index(target)`, un bucle o `in`) es correcta pero
falla el test de rendimiento: ¡no basta con encontrar el pivote y luego recorrer!
"""
from __future__ import annotations


def search(nums: list[int], target: int) -> int:
    raise NotImplementedError
