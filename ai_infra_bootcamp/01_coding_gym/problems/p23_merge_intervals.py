"""p23 · Merge Intervals

## Enunciado
Te dan una lista `intervals` de intervalos cerrados `[start, end]` (con `start <= end`), **sin ordenar**.
Fusiona todos los que se solapen y devuelve la lista de intervalos resultante, **ordenada por `start`** y sin solapamientos.

Reglas:
- Dos intervalos que **comparten un extremo** también se fusionan: `[1, 4]` y `[4, 5]` dan `[1, 5]`.
  Si hay un hueco entre ellos (`[1, 2]` y `[3, 4]`), se quedan separados.
- Un intervalo contenido en otro desaparece dentro de él.
- Cada intervalo del resultado es una **lista** `[start, end]` nueva: no modifiques `intervals` (ni reordenes la lista, ni cambies sus
  listas internas) y no devuelvas objetos que compartan memoria con la entrada.
- Si `intervals` está vacío, devuelve `[]`.

(Útil, por ejemplo, para unir ventanas de mantenimiento o ráfagas de logs que se solapan.)

## Ejemplos
- `merge([[1, 3], [2, 6], [8, 10], [15, 18]])` → `[[1, 6], [8, 10], [15, 18]]`
- `merge([[1, 4], [4, 5]])` → `[[1, 5]]`
- `merge([[1, 4], [0, 4]])` → `[[0, 4]]`
- `merge([[1, 4], [2, 3]])` → `[[1, 4]]`

## Restricciones
- `0 <= len(intervals) <= 200_000`; los extremos son enteros entre `-10^9` y `10^9` (pueden repetirse y ser negativos).
- Los intervalos de entrada pueden llegar en cualquier orden.

## Complejidad esperada
Tiempo **O(n log n)** (dominado por la ordenación), memoria **O(n)**. Comparar cada intervalo con todos los ya fusionados (O(n²))
pasa los casos pequeños pero falla el test de rendimiento.
"""
from __future__ import annotations


def merge(intervals: list[list[int]]) -> list[list[int]]:
    raise NotImplementedError
