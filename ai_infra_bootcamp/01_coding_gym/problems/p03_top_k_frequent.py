"""p03 · Top K Frequent Elements

## Enunciado
Dado un array de enteros `nums` y un entero `k`, devuelve los `k` **valores más frecuentes** de `nums`
(los valores, no sus frecuencias).

## Ejemplos
- `top_k_frequent([1, 1, 1, 2, 2, 3], 2)` → `[1, 2]`
- `top_k_frequent([1], 1)` → `[1]`
- `top_k_frequent([4, 4, 4, 4, 5, 5, 5, 6, 6, 7], 3)` → `[4, 5, 6]`
- `top_k_frequent([-1, -1, 0, 0, 0, 9], 1)` → `[0]`

## Restricciones
- `1 <= len(nums) <= 100_000`; valores entre `-10^9` y `10^9` (pueden ser negativos o cero).
- `1 <= k <=` número de valores distintos de `nums`.
- **La respuesta es única:** no hay empate en el corte, es decir, el `k`-ésimo valor más frecuente aparece
  estrictamente más veces que el `(k+1)`-ésimo (si existe). Entre los que quedan dentro del top-k sí puede haber empates.
- **Orden libre:** devuelve una lista de `k` enteros distintos en cualquier orden.
  Los tests comparan los resultados como conjuntos.
- No modifiques `nums`.

## Complejidad esperada
Tiempo **O(n)** con buckets por frecuencia, u **O(n log k)** con un heap de tamaño `k`; memoria **O(n)**.

## Notas
Contar cada valor distinto recorriendo la lista entera (p. ej. `nums.count(x)` para cada `x`) es **O(n·d)**, con `d` valores
distintos, y falla el test de rendimiento. Ordenar todas las frecuencias (O(d log d)) también supera los tests, pero en una
entrevista te pedirán la versión con heap o buckets.
"""
from __future__ import annotations


def top_k_frequent(nums: list[int], k: int) -> list[int]:
    raise NotImplementedError
