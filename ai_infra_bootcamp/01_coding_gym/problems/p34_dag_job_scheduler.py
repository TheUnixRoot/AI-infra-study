"""p34 · Jobs en DAG: ciclos, niveles y ejecución paralela

## Enunciado
Un orquestador (estilo Airflow / Argo Workflows) recibe un pipeline de jobs con dependencias:
`deps[job]` es la lista de jobs que tienen que **terminar antes** de que `job` empiece. Un job que solo aparece dentro de
alguna lista de dependencias también es un job (sin dependencias propias). Las listas pueden tener duplicados (cuentan una vez).
**No modifiques `deps`.**

**1. `levels(deps) -> list[list[str]]`**: agrupa los jobs por **nivel** de ejecución.
- Nivel 0: los jobs sin dependencias. Nivel `k`: los jobs cuyas dependencias están todas en niveles `< k` y alguna en `k-1`
  (es decir, la longitud del camino de dependencias más largo que llega a ellos). Cada nivel, **ordenado alfabéticamente**.
- Todos los jobs de un nivel podrían ejecutarse en paralelo. `levels({})` → `[]`.
- Si hay un ciclo, lanza `CycleError(cycle)` (definida abajo) con un ciclo **concreto**: una lista `[a, b, ..., a]`
  donde cada job depende del siguiente (`b in deps[a]`, ...) y el primero se repite al final. Una autodependencia es
  `[a, a]`. Si hay varios ciclos, vale cualquiera.

**2. `schedule(durations, deps, workers) -> tuple[int, dict[str, int]]`**: simula la ejecución con `workers` workers.
- `durations[job]` es un entero `>= 1` (unidades de tiempo). Los jobs son las claves de `durations`.
- Lanza `ValueError` si `workers` no es un `int >= 1`, si alguna duración no es un `int >= 1` (un `bool` no vale) o si algún
  job que aparece en `deps` (como clave o como dependencia) no está en `durations`. Con ciclos, `CycleError`.
- Simulación por eventos desde `t = 0`. Un job está **listo** cuando todas sus dependencias han terminado (un job que termina
  en `t` libera a sus dependientes **en `t`**). En cada instante, primero se procesan **todos** los jobs que terminan en ese
  instante y después, mientras haya workers libres y jobs listos, se arranca el de **mayor prioridad**:
  prioridad = **camino crítico** del job = `durations[job] + max(camino crítico de sus dependientes directos)`
  (0 si no tiene dependientes). Empate: el de nombre alfabéticamente menor. Nunca se deja un worker ocioso si hay un job listo.
- Devuelve `(makespan, start)`: `makespan` es el instante en que termina el último job (`0` si no hay jobs) y `start[job]`
  el instante en que empezó cada job.

## Ejemplos
```python
deps = {"train": ["preprocess", "download_ckpt"], "preprocess": ["download_data"],
        "eval": ["train"], "export": ["train"]}
levels(deps)
# → [["download_ckpt", "download_data"], ["preprocess"], ["train"], ["eval", "export"]]

durations = {"download_data": 3, "download_ckpt": 5, "preprocess": 4, "train": 10, "eval": 2, "export": 1}
# caminos críticos: download_data 19, download_ckpt 17, preprocess 16, train 12, eval 2, export 1
schedule(durations, deps, 1)
# → (25, {"download_data": 0, "download_ckpt": 3, "preprocess": 8, "train": 12, "eval": 22, "export": 24})
schedule(durations, deps, 2)
# → (19, {"download_data": 0, "download_ckpt": 0, "preprocess": 3, "train": 7, "eval": 17, "export": 17})

levels({"a": ["b"], "b": ["c"], "c": ["a"]})   # lanza CycleError; e.cycle == ["a", "b", "c", "a"] (u otra rotación válida)
```

## Restricciones
- Hasta 50 000 jobs y 200 000 dependencias; puede haber **cadenas de decenas de miles de jobs**: una DFS recursiva desborda la
  pila (en el navegador, antes aún). Usa una pila explícita.
- Solo stdlib (`heapq`, `collections`...). `graphlib.TopologicalSorter` sirve de referencia en la documentación, pero aquí se
  pide construirlo tú (niveles, ciclo concreto y simulación).

## Complejidad esperada
`levels` y la detección del ciclo: **O(V + E)** (más ordenar cada nivel). `schedule`: **O((V + E) log V)** con colas de prioridad.
Buscar los jobs listos recorriendo todos los jobs en cada nivel o en cada evento es O(V²) y no pasa el test de rendimiento.
"""
from __future__ import annotations


class CycleError(ValueError):
    """Hay un ciclo de dependencias. `cycle` = [a, b, ..., a]: cada job depende del siguiente."""

    def __init__(self, cycle: list[str]) -> None:
        super().__init__("ciclo de dependencias: " + " -> ".join(cycle))
        self.cycle = cycle


def levels(deps: dict[str, list[str]]) -> list[list[str]]:
    raise NotImplementedError


def schedule(durations: dict[str, int], deps: dict[str, list[str]], workers: int) -> tuple[int, dict[str, int]]:
    raise NotImplementedError
