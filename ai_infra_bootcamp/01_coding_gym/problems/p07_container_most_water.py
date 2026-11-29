"""p07 · Container With Most Water

## Enunciado
Tienes un array de enteros no negativos `height`: `height[i]` es la altura de una línea vertical situada en `x = i`.
Elige dos líneas `i < j`. Junto con el eje X forman un contenedor de **ancho** `j - i` y **altura**
`min(height[i], height[j])` (el agua no puede superar a la línea más baja y el contenedor no se inclina).
Devuelve el **área máxima** `min(height[i], height[j]) * (j - i)` que se puede conseguir.

## Ejemplos
- `max_area([1, 8, 6, 2, 5, 4, 8, 3, 7])` → `49` (líneas de altura 8 y 7, en los índices 1 y 8: `min(8, 7) * 7`)
- `max_area([1, 1])` → `1`
- `max_area([4, 3, 2, 1, 4])` → `16` (los dos 4 de los extremos: `4 * 4`)
- `max_area([1, 2, 1])` → `2`

## Restricciones
- `0 <= len(height) <= 100_000`; `0 <= height[i] <= 100_000` (puede haber alturas 0).
- Con menos de 2 líneas no hay contenedor: devuelve `0`.
- Devuelve un entero (el área, no los índices). No modifiques `height`.

## Complejidad esperada
Tiempo **O(n)**, memoria **O(1)**. Probar todos los pares (O(n²)) pasa los casos pequeños pero falla el test de rendimiento.
"""
from __future__ import annotations


def max_area(height: list[int]) -> int:
    raise NotImplementedError
