"""p13 · Find Median from Data Stream

## Enunciado
Diseña una clase `MedianFinder` que reciba números uno a uno y pueda devolver en cualquier momento la **mediana**
de todos los números recibidos hasta entonces:

- `MedianFinder()`: crea una estructura vacía.
- `add_num(num)`: añade un número (`int` o `float`) al flujo.
- `find_median()`: devuelve la mediana como `float`:
  - con una cantidad **impar** de números, el elemento central de la lista ordenada;
  - con una cantidad **par**, la media de los dos elementos centrales.

Garantía: `find_median()` solo se llama cuando ya se ha añadido al menos un número.
Los números pueden repetirse y llegan en cualquier orden.

## Ejemplos
```
mf = MedianFinder()
mf.add_num(1)
mf.add_num(2)
mf.find_median()   # → 1.5
mf.add_num(3)
mf.find_median()   # → 2.0
```
- Tras añadir `5` solo: `find_median()` → `5.0` (siempre un `float`, aunque entren enteros).
- Tras añadir `1.5`, `2.5`: `find_median()` → `2.0`.
- Tras añadir `-1`, `-3`, `-2`, `-4`: `find_median()` → `-2.5`.

## Restricciones
- Hasta `300_000` llamadas en total, mezclando `add_num` y `find_median` en cualquier orden.
- Valores entre `-10^9` y `10^9` (enteros o con decimales).

## Complejidad esperada
`add_num` en **O(log n)**, `find_median` en **O(1)**; memoria **O(n)**. Reordenar la lista en cada consulta
(o insertar en una lista ordenada con `insort`) es correcto con pocos datos pero falla el test de rendimiento.
"""
from __future__ import annotations


class MedianFinder:
    def __init__(self) -> None:
        raise NotImplementedError

    def add_num(self, num: int | float) -> None:
        raise NotImplementedError

    def find_median(self) -> float:
        raise NotImplementedError
