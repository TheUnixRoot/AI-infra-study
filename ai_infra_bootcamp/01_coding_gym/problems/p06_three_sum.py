"""p06 · 3Sum

## Enunciado
Dado un array de enteros `nums`, devuelve **todas las tripletas únicas** `[a, b, c]` de elementos en tres posiciones
distintas `i`, `j`, `k` tales que `a + b + c == 0`. "Única" se entiende por **valores**: `[-1, 0, 1]` y `[1, 0, -1]` son la
misma tripleta y solo debe aparecer una vez.

## Ejemplos
- `three_sum([-1, 0, 1, 2, -1, -4])` → `[[-1, -1, 2], [-1, 0, 1]]`
- `three_sum([0, 1, 1])` → `[]`
- `three_sum([0, 0, 0])` → `[[0, 0, 0]]`
- `three_sum([0, 0, 0, 0])` → `[[0, 0, 0]]` (cuatro ceros dan una sola tripleta de valores)

## Restricciones
- `0 <= len(nums) <= 3000`; valores entre `-10^5` y `10^5` (negativos, cero y muchos duplicados permitidos).
- Con menos de 3 elementos devuelve `[]`.
- **Orden libre:** las tripletas pueden salir en cualquier orden y los valores dentro de una tripleta también.
  Los tests normalizan la salida (ordenan cada tripleta y la lista de tripletas) antes de comparar, y exigen que no haya tripletas repetidas.
- Cada tripleta es una lista de 3 enteros. Puedes modificar `nums` (p. ej. ordenarlo in situ).

## Complejidad esperada
Tiempo **O(n²)**, memoria extra **O(1)** sin contar la salida (si ordenas una copia, O(n)). Probar todas las tripletas (O(n³)) falla el
test de rendimiento, y una solución O(n²) que **no salta los duplicados** se degrada con entradas como «3000 ceros» o «3000 valores
entre -3 y 3».
"""
from __future__ import annotations


def three_sum(nums: list[int]) -> list[list[int]]:
    raise NotImplementedError
