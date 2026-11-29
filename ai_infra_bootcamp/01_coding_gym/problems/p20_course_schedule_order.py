"""p20 · Course Schedule II (Topological Sort)

## Enunciado
Un pipeline tiene `num_courses` tareas numeradas de `0` a `num_courses - 1` (piensa en jobs de un DAG de entrenamiento/ETL).
`prerequisites` es una lista de pares `[a, b]` con el significado: "la tarea `a` solo puede ejecutarse **después** de la tarea `b`"
(arista `b → a`).

Devuelve una lista con **un orden de ejecución válido** que contenga las `num_courses` tareas exactamente una vez y en el que
cada `b` aparezca antes que su `a`. Si hay varios órdenes válidos, **vale cualquiera** (los tests validan el orden, no comparan
con una lista concreta). Si es **imposible** (hay una dependencia circular, incluida una tarea que depende de sí misma),
devuelve la lista vacía `[]`.

Implementa el algoritmo a mano (orden topológico con detección explícita de ciclos). `graphlib.TopologicalSorter` existe en la
biblioteca estándar, pero aquí el objetivo es dominar el algoritmo y gestionar el ciclo devolviendo `[]` en vez de lanzar una excepción.
No modifiques `prerequisites`.

## Ejemplos
- `find_order(2, [[1, 0]])` → `[0, 1]`
- `find_order(4, [[1, 0], [2, 0], [3, 1], [3, 2]])` → `[0, 1, 2, 3]` o `[0, 2, 1, 3]` (ambos son válidos)
- `find_order(2, [[1, 0], [0, 1]])` → `[]` (ciclo)
- `find_order(3, [])` → cualquier permutación de `0, 1, 2`

## Restricciones
- `1 <= num_courses <= 200_000`, `0 <= len(prerequisites) <= 300_000`, `0 <= a, b < num_courses`.
- Pueden aparecer pares repetidos y autodependencias `[a, a]` (que son un ciclo).
- Las cadenas de dependencias pueden ser muy largas (miles de tareas encadenadas): evita la recursión profunda.

## Complejidad esperada
Tiempo **O(V + E)**, memoria **O(V + E)**. Una solución que, en cada paso, vuelve a recorrer todos los nodos o todas las
aristas para buscar la siguiente tarea (O(V · E)) o que usa `list.pop(0)` como cola falla el test de rendimiento.
"""
from __future__ import annotations


def find_order(num_courses: int, prerequisites: list[list[int]]) -> list[int]:
    raise NotImplementedError
