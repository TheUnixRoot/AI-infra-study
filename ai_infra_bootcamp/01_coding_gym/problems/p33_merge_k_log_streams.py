"""p33 · Merge de K streams de logs ordenados por timestamp

## Enunciado
Cada nodo de un clúster escribe su log ordenado por tiempo. Para depurar un incidente necesitas **una sola línea de tiempo**
con los logs de los K nodos mezclados, sin cargarlos enteros en memoria (pueden ser enormes, o incluso `tail -f` infinitos).
Implementa `merge_logs`.

**API**
- `merge_logs(*streams, key=None, check_sorted=False) -> Iterator`.
- Cada `stream` es un **iterable** (lista, tupla, generador, fichero...) de registros, normalmente `(timestamp, line)`,
  **ya ordenado de forma no decreciente** por clave. La clave de un registro es `key(registro)`; por defecto `registro[0]`.
  Los streams pueden estar vacíos y pueden ser **infinitos**. `merge_logs()` sin streams devuelve un iterador vacío.
- El resultado es un **iterador** (no una lista) que emite **los mismos objetos** registro que leyó (sin copiarlos ni
  modificarlos) ordenados por clave. **Desempate:** si dos registros tienen la misma clave, va antes el del stream de
  **menor índice** (posición del stream en los argumentos); los registros de un mismo stream conservan su orden.
- **Pereza estricta:** llamar a `merge_logs(...)` no lee nada de los streams (ni siquiera llama a `iter()` sobre ellos).
  Para producir los primeros `n` registros se leen como mucho `n + K` registros en total (un adelanto de uno por stream).
  Memoria **O(K)**: nunca se materializa un stream.
- Solo se comparan **claves** (y, en empate, el índice de stream): nunca los registros ni las líneas, que pueden ser de un
  tipo no comparable (dicts, objetos...). Con claves iguales no puede lanzar `TypeError`.
- `check_sorted=True` detecta streams mal ordenados: si al leer un registro de un stream su clave es **menor** que la del
  registro anterior de ese mismo stream, lanza `UnsortedStreamError(i)` con `i` el índice de ese stream. Se lanza en el
  `next()` en el que se lee ese registro, no antes (los registros anteriores pueden haberse emitido ya).
  Claves iguales seguidas son válidas. Con `check_sorted=False` (por defecto) no se comprueba nada.

## Ejemplos
```python
a = [(1, "a1"), (4, "a2"), (9, "a3")]
b = [(2, "b1"), (4, "b2")]
list(merge_logs(a, b, []))
# → [(1, "a1"), (2, "b1"), (4, "a2"), (4, "b2"), (9, "a3")]    (empate en 4: primero el stream 0)

def ticks(start, step, name):                    # stream INFINITO
    t = start
    while True:
        yield (t, f"{name}@{t}")
        t += step

list(islice(merge_logs(ticks(0, 3, "x"), ticks(1, 2, "y")), 5))
# → [(0, "x@0"), (1, "y@1"), (3, "x@3"), (3, "y@3"), (5, "y@5")]

list(merge_logs([(1, "a"), (5, "b"), (3, "c")], check_sorted=True))   # lanza UnsortedStreamError(0)
```

## Restricciones
- `0 <= K <= 10_000` streams, hasta ~1 000 000 de registros en total en el test de rendimiento.
- Solo stdlib. Se espera `heapq` (la pregunta de entrevista es construir tú el *k-way merge*).

## Complejidad esperada
Tiempo **O(N log K)** (N = registros emitidos), memoria **O(K)**. Buscar el mínimo recorriendo los K frentes en cada paso es
O(N·K) y no pasa el test de rendimiento; concatenar y ordenar es O(N) en memoria y revienta con streams infinitos.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Iterator


class UnsortedStreamError(ValueError):
    """Un stream no estaba ordenado (solo con `check_sorted=True`). `stream_index` es el índice del stream."""

    def __init__(self, stream_index: int) -> None:
        super().__init__(f"el stream {stream_index} no está ordenado")
        self.stream_index = stream_index


def merge_logs(
    *streams: Iterable[Any],
    key: Callable[[Any], Any] | None = None,
    check_sorted: bool = False,
) -> Iterator[Any]:
    raise NotImplementedError
