"""p15 · Koko Eating Bananas (búsqueda binaria sobre la respuesta)

## Enunciado
Koko tiene `n` montones de bananas: el montón `i` tiene `piles[i]` bananas. Los guardias vuelven en `h` horas.
Koko elige una **velocidad** entera `k` (bananas por hora). Cada hora elige un montón y se come `k` bananas de él;
si el montón tiene menos de `k`, se las come todas y **no come nada más** durante esa hora.

Devuelve el **mínimo** entero `k` con el que Koko se come todas las bananas en `h` horas o menos.
No modifiques `piles`.

## Ejemplos
- `min_eating_speed([3, 6, 7, 11], 8)` → `4` (con `k = 4`: 1 + 2 + 2 + 3 = 8 horas; con `k = 3` serían 10)
- `min_eating_speed([30, 11, 23, 4, 20], 5)` → `30`
- `min_eating_speed([30, 11, 23, 4, 20], 6)` → `23`
- `min_eating_speed([10], 3)` → `4` (con `k = 4`: 3 horas)
- `min_eating_speed([5, 5, 5], 100)` → `1`

## Restricciones
- `1 <= len(piles) <= h <= 10^9` (así siempre existe una solución).
- `1 <= piles[i] <= 10^9`.

## Complejidad esperada
Tiempo **O(n · log(max(piles)))**, memoria **O(1)**. Probar `k = 1, 2, 3, ...` hasta que sirva es correcto con montones
pequeños pero falla el test de rendimiento (las respuestas llegan a decenas de miles y los montones, a 10^9).
"""
from __future__ import annotations


def min_eating_speed(piles: list[int], h: int) -> int:
    raise NotImplementedError
