"""p12 · Kth Largest Element in a Stream

## Enunciado
Diseña una clase `KthLargest` que mantenga el **k-ésimo elemento más grande** de un flujo de números
(en el orden de la lista ordenada de mayor a menor: los **duplicados cuentan**, no es el k-ésimo valor distinto).

- `KthLargest(k, nums)`: inicializa el objeto con el entero `k` y el flujo inicial `nums` (que puede estar vacío).
- `add(val)`: añade `val` al flujo y devuelve el k-ésimo elemento más grande del flujo **hasta ese momento**.

Garantía: `len(nums) >= k - 1`, de modo que en cada llamada a `add` el flujo ya tiene al menos `k` elementos
(el que se acaba de añadir incluido). No modifiques la lista `nums` que recibes.

## Ejemplos
```
kl = KthLargest(3, [4, 5, 8, 2])
kl.add(3)   # flujo: 8 5 4 3 2        → 4
kl.add(5)   # flujo: 8 5 5 4 3 2      → 5
kl.add(10)  # flujo: 10 8 5 5 4 3 2   → 5
kl.add(9)   # flujo: 10 9 8 5 5 ...   → 8
kl.add(4)   # flujo: 10 9 8 5 5 4 ... → 8
```
- `KthLargest(1, []).add(-3)` → `-3` (con `k = 1` es el máximo).
- `KthLargest(2, [5, 5]).add(5)` → `5` (los duplicados cuentan).

## Restricciones
- `1 <= k <= 200_000`, `0 <= len(nums) <= 200_000`, hasta `200_000` llamadas a `add`.
- Valores enteros entre `-10^9` y `10^9` (pueden repetirse).

## Complejidad esperada
`add` en **O(log k)**; memoria **O(k)** (no guardes todo el flujo). Reordenar toda la lista en cada `add`
(o insertar en una lista ordenada con `insort`) es correcto con pocos datos pero falla el test de rendimiento.
"""
from __future__ import annotations


class KthLargest:
    def __init__(self, k: int, nums: list[int]) -> None:
        raise NotImplementedError

    def add(self, val: int) -> int:
        raise NotImplementedError
