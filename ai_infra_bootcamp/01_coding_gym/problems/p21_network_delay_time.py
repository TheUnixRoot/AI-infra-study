"""p21 · Network Delay Time (Dijkstra)

## Enunciado
Una red dirigida tiene `n` nodos numerados de `1` a `n`. `times` es una lista de aristas `[u, v, w]`: una señal que sale de `u`
tarda `w` unidades de tiempo en llegar a `v` (solo en ese sentido). Se emite una señal desde el nodo `k`
(piensa en un orquestador que propaga un artefacto o una orden de reinicio por un clúster) y, al llegar a un nodo, se reenvía
por todas sus aristas salientes.

Devuelve el **tiempo mínimo** que tarda la señal en llegar a **todos** los nodos, es decir, el máximo de las distancias mínimas
desde `k`. Si algún nodo es inalcanzable, devuelve `-1`. Si `n == 1`, la respuesta es `0`. No modifiques `times`.

## Ejemplos
- `network_delay_time([[2, 1, 1], [2, 3, 1], [3, 4, 1]], 4, 2)` → `2`
- `network_delay_time([[1, 2, 1]], 2, 1)` → `1`
- `network_delay_time([[1, 2, 1]], 2, 2)` → `-1` (el nodo 1 es inalcanzable desde el 2: las aristas son dirigidas)
- `network_delay_time([[1, 2, 10], [1, 3, 1], [3, 2, 1]], 3, 1)` → `2` (el camino más corto no es el de menos aristas)

## Restricciones
- `1 <= n <= 20_000`, `1 <= k <= n`, `0 <= len(times) <= 100_000`.
- `1 <= u, v <= n`, `0 <= w <= 10_000` (los pesos son **no negativos**, y el 0 es válido). Puede haber aristas paralelas,
  bucles `[u, u, w]` y ciclos en el grafo.

## Complejidad esperada
Tiempo **O(E log V)** con una cola de prioridad (`heapq`), memoria **O(V + E)**. Un Dijkstra que busca el mínimo recorriendo
todos los nodos (O(V²)) pasa los casos pequeños pero falla el test de rendimiento.
"""
from __future__ import annotations


def network_delay_time(times: list[list[int]], n: int, k: int) -> int:
    raise NotImplementedError
