"""p37 · Reparto justo multi-recurso entre equipos: Dominant Resource Fairness (DRF)

## Enunciado
Varios equipos comparten un clúster con **varios recursos** (GPUs, CPUs, memoria...). Cada equipo lanza tareas iguales entre
sí: `demands[team]` es lo que pide **una** tarea de ese equipo. Repartir "una GPU por cabeza" no es justo cuando un equipo
necesita sobre todo CPU y otro sobre todo GPU. **DRF** (Ghodsi et al., NSDI 2011) iguala la **cuota dominante**:

- La cuota de un equipo en un recurso `r` es `usado_r / capacity[r]`. Su **cuota dominante** es la mayor de esas cuotas.
  Con pesos, la cuota dominante se divide por `weights[team]` (un equipo con peso 2 "merece" el doble).
- **Llenado progresivo**: mientras quede algún equipo candidato, elige el de **menor cuota dominante** (empate: nombre
  alfabéticamente menor) y dale **una** tarea más si cabe en lo que queda libre de **todos** los recursos.
  Si no cabe, ese equipo deja de ser candidato (los recursos libres solo disminuyen: ya no cabrá nunca) y sigues con los demás.
  Un equipo también deja de ser candidato al llegar a `max_tasks[team]` (las tareas que tiene pendientes).

Implementa **`drf_allocate(capacity, demands, max_tasks=None, weights=None) -> dict[str, int]`**: número de tareas
asignadas a cada equipo de `demands` (incluidos los que reciben 0).

- `capacity`: `{recurso: int > 0}`. `demands`: `{equipo: {recurso: int >= 0}}`; un recurso que no aparece en la demanda
  cuenta como 0. `max_tasks`: `{equipo: int >= 0}` (sin entrada = sin límite). `weights`: `{equipo: int >= 1}` (por defecto 1).
- `ValueError` si: una capacidad no es `int > 0`; una demanda usa un recurso que no está en `capacity` o tiene un valor
  que no es `int >= 0`; la demanda de un equipo es **toda cero** (tendría infinitas tareas); un `max_tasks`/`weights` es de
  un equipo que no está en `demands` o tiene un valor no válido. (`bool` no cuenta como `int`.)
- Las comparaciones de cuotas deben ser **exactas** (`2/9 * 3` y `1/3 * 2` empatan): no uses `float`.
- No modifiques los argumentos.

## Ejemplos
```python
# El ejemplo del artículo: 9 CPUs y 18 GB. A pide <1 CPU, 4 GB> (dominante: memoria), B <3 CPU, 1 GB> (dominante: CPU).
drf_allocate({"cpu": 9, "mem": 18}, {"A": {"cpu": 1, "mem": 4}, "B": {"cpu": 3, "mem": 1}})
# → {"A": 3, "B": 2}    (A usa 3 CPU y 12 GB: cuota 2/3; B usa 6 CPU y 2 GB: cuota 2/3)

drf_allocate({"gpu": 8}, {"vision": {"gpu": 1}, "nlp": {"gpu": 2}})
# → {"vision": 4, "nlp": 2}    (secuencia: nlp, vision, vision, nlp, vision, vision; empate a 4/8 y ya no cabe nada)
drf_allocate({"gpu": 8}, {"vision": {"gpu": 1}, "nlp": {"gpu": 2}}, max_tasks={"nlp": 1})
# → {"vision": 6, "nlp": 1}    (nlp no tiene más trabajo: vision aprovecha el resto)
drf_allocate({"gpu": 8}, {"a": {"gpu": 1}, "b": {"gpu": 1}}, weights={"a": 3})
# → {"a": 6, "b": 2}
```

## Restricciones
- Hasta 2 000 equipos, 20 recursos y 10^5 tareas asignadas en total.
- Solo stdlib (`heapq`, `fractions`, `math`...).

## Complejidad esperada
**O(T · log E + E · R)**, con T tareas asignadas, E equipos y R recursos (cola de prioridad por cuota dominante).
Buscar en cada paso el equipo de menor cuota recorriendo todos es O(T · E) y no pasa el test de rendimiento.

## Notas
DRF es la base de la política de reparto de Mesos y YARN; Kueue usa la misma idea (*fair sharing* con pesos sobre la
cuota dominante) para decidir qué ClusterQueue presta o recupera cuota en una cohorte.
"""
from __future__ import annotations


def drf_allocate(
    capacity: dict[str, int],
    demands: dict[str, dict[str, int]],
    max_tasks: dict[str, int] | None = None,
    weights: dict[str, int] | None = None,
) -> dict[str, int]:
    raise NotImplementedError
