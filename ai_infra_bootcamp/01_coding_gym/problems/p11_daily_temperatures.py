"""p11 · Daily Temperatures (monotonic stack)

## Enunciado
Dada una lista de enteros `temperatures` con la temperatura de cada día, devuelve una lista `answer` de la misma
longitud donde `answer[i]` es el **número de días que hay que esperar** a partir del día `i` para encontrar una
temperatura **estrictamente mayor** que `temperatures[i]`. Si no hay ningún día futuro más cálido, `answer[i] = 0`.

Devuelve una lista nueva y no modifiques `temperatures`.

## Ejemplos
- `daily_temperatures([73, 74, 75, 71, 69, 72, 76, 73])` → `[1, 1, 4, 2, 1, 1, 0, 0]`
- `daily_temperatures([30, 40, 50, 60])` → `[1, 1, 1, 0]`
- `daily_temperatures([30, 60, 90])` → `[1, 1, 0]`
- `daily_temperatures([70, 70, 70])` → `[0, 0, 0]` (igual no es "más cálido")
- `daily_temperatures([])` → `[]`

## Restricciones
- `0 <= len(temperatures) <= 200_000`.
- Valores enteros cualesquiera (en el problema original van de 30 a 100, pero no te apoyes en ese rango).

## Complejidad esperada
Tiempo **O(n)**, memoria **O(n)**. La solución de fuerza bruta (para cada día, mirar los siguientes)
es O(n²): funciona con listas pequeñas pero falla el test de rendimiento.
"""
from __future__ import annotations


def daily_temperatures(temperatures: list[int]) -> list[int]:
    raise NotImplementedError
