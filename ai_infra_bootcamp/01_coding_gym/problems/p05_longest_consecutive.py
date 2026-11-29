"""p05 · Longest Consecutive Sequence

## Enunciado
Dado un array de enteros **sin ordenar** `nums`, devuelve la longitud de la secuencia de valores consecutivos
(`x, x+1, x+2, ...`) más larga que se puede formar con sus elementos. Los elementos no tienen por qué estar
contiguos ni ordenados dentro de `nums`, y los duplicados cuentan una sola vez.

## Ejemplos
- `longest_consecutive([100, 4, 200, 1, 3, 2])` → `4` (la secuencia `1, 2, 3, 4`)
- `longest_consecutive([0, 3, 7, 2, 5, 8, 4, 6, 0, 1])` → `9` (la secuencia `0, 1, ..., 8`)
- `longest_consecutive([1, 0, 1, 2])` → `3` (la secuencia `0, 1, 2`; el `1` repetido cuenta una vez)
- `longest_consecutive([])` → `0`

## Restricciones
- `0 <= len(nums) <= 200_000`; valores entre `-10^9` y `10^9` (negativos, cero y duplicados permitidos).
- Si `nums` está vacío devuelve `0`.
- No modifiques `nums`.

## Complejidad esperada
Tiempo **O(n)**, memoria **O(n)**. Los tests de rendimiento penalizan lo cuadrático (p. ej. arrancar una cuenta desde **cada**
elemento aunque no sea el inicio de una secuencia).

## Notas
Ordenar `nums` y recorrerlo (O(n log n)) también supera los tests, porque a este tamaño no se distingue de O(n); en una entrevista
te pedirán la versión lineal.
"""
from __future__ import annotations


def longest_consecutive(nums: list[int]) -> int:
    raise NotImplementedError
