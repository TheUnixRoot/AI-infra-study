"""p19 · Number of Islands

## Enunciado
Te dan un mapa `grid`: una lista de filas, y cada fila es una lista de cadenas `"1"` (tierra) o `"0"` (agua).
Devuelve el número de **islas**. Una isla es un conjunto maximal de celdas `"1"` conectadas en **horizontal o vertical**
(4 vecinos): las diagonales **no** conectan, y el mapa **no** se "envuelve" (la primera y la última columna, o fila, no son vecinas).

Piensa en ello como contar los grupos independientes de nodos libres en un mapa de racks. Una isla puede rodear un lago de agua
y, dentro de ese lago, puede haber otra isla distinta. **No modifiques `grid`**: trabaja con una copia o con una estructura `visited` propia.

## Ejemplos
- `num_islands([["1","1","1","1","0"], ["1","1","0","1","0"], ["1","1","0","0","0"], ["0","0","0","0","0"]])` → `1`
- `num_islands([["1","1","0","0","0"], ["1","1","0","0","0"], ["0","0","1","0","0"], ["0","0","0","1","1"]])` → `3`
- `num_islands([["1","0"], ["0","1"]])` → `2` (las diagonales no conectan)
- `num_islands([])` → `0`

## Restricciones
- `0 <= filas, columnas <= 1000` (hasta 1 000 000 de celdas); todas las filas tienen la misma longitud.
- Cada celda es exactamente `"1"` o `"0"`.
- Una única isla puede tener ~500 000 celdas con forma de serpiente: un DFS **recursivo** fallará con `RecursionError`.
  Usa una pila o una cola explícita (DFS/BFS iterativo) o *union-find*.

## Complejidad esperada
Tiempo **O(filas · columnas)**, memoria **O(filas · columnas)** en el peor caso (la estructura `visited`).
Una solución que reexamina o copia todo el mapa por cada isla (O(islas · celdas)) falla el test de rendimiento.
"""
from __future__ import annotations


def num_islands(grid: list[list[str]]) -> int:
    raise NotImplementedError
