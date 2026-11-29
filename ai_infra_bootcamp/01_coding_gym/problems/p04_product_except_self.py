"""p04 · Product of Array Except Self

## Enunciado
Dado un array de enteros `nums`, devuelve un array `answer` tal que `answer[i]` es el **producto de todos los
elementos de `nums` excepto `nums[i]`**.

**Prohibido usar la división** (`/`, `//`, `%`, `divmod`, potencias negativas). Hay ceros en la entrada, y aunque no los
hubiera, el problema pide resolverlo solo con productos. Un test comprueba que no divides: los elementos que recibe tu
función rechazan esas operaciones.

## Ejemplos
- `product_except_self([1, 2, 3, 4])` → `[24, 12, 8, 6]`
- `product_except_self([-1, 1, 0, -3, 3])` → `[0, 0, 9, 0, 0]`
- `product_except_self([2, 3])` → `[3, 2]`

## Restricciones
- `2 <= len(nums) <= 200_000`; los elementos pueden ser negativos o cero. Los productos usan enteros de Python (sin
  desbordamiento). Los tests de rendimiento usan valores pequeños para que los productos no sean números gigantes.
- Devuelve una lista nueva de `len(nums)` enteros y **no modifiques `nums`**.
- Sin división. Con **uno** o con **varios** ceros el resultado es distinto: asegúrate de cubrir ambos casos.

## Complejidad esperada
Tiempo **O(n)**, memoria extra **O(1)** sin contar la lista de salida (esto último no se mide automáticamente, pero es lo que se pide
en la entrevista). Calcular cada producto desde cero (O(n²)) falla el test de rendimiento.
"""
from __future__ import annotations


def product_except_self(nums: list[int]) -> list[int]:
    raise NotImplementedError
