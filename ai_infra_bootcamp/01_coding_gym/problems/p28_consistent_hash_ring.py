"""p28 · Consistent Hashing Ring con nodos virtuales

## Enunciado
Tienes `N` réplicas de vLLM detrás de un router. vLLM reutiliza el KV-cache de los prompts que comparten prefijo
(*Automatic Prefix Caching*), así que conviene enviar siempre las peticiones con el **mismo prefijo de prompt** a la
**misma réplica**: es la que tiene más probabilidad de tener el prefix cache caliente. Con `hash(prefijo) % N` cualquier
cambio de `N` (autoscaling, una réplica que cae) reasigna casi todas las claves y vacía todas las cachés. Un **anillo de hash
consistente** mueve solo ≈ `1/N` de las claves. Implementa `HashRing(nodes=(), vnodes=100)`.

### Definición exacta del anillo (los tests la comprueban)
- **Función de posición.** `pos(s)` = los **primeros 8 bytes** de `hashlib.sha256(s.encode("utf-8")).digest()` leídos como
  entero **big-endian sin signo** (un punto del anillo `[0, 2^64)`). **No uses `hash()` de Python:** para `str` está *salado por
  proceso* (`PYTHONHASHSEED`), de modo que dos réplicas del router discreparían sobre quién es el dueño de una clave.
- **Nodos virtuales.** Un nodo de nombre `name` y peso `weight` (entero `>= 1`) coloca `vnodes * weight` puntos en el anillo,
  en las posiciones `pos(f"{name}#{i}")` para `i = 0 .. vnodes*weight - 1`.
- **Dueño de una clave.** Se calcula `p = pos(key)` y se recorre el anillo en sentido horario: el dueño es el nodo del
  **primer punto con posición `>= p`** (si `p` coincide exactamente con un punto, ese punto es el dueño) y, si no hay ninguno,
  se da la vuelta al principio del anillo (el punto de menor posición).

### API
- `HashRing(nodes=(), vnodes=100)`: `nodes` es un iterable de nombres (`str`) que se añaden con peso 1, en ese orden.
  `vnodes` es un entero `>= 1` (si no, `ValueError`): nodos virtuales por unidad de peso.
- `add_node(name, weight=1) -> None`: añade el nodo. `ValueError` si `name` ya está en el anillo o si `weight` no es un
  entero `>= 1`. Si lanza, el anillo no cambia.
- `remove_node(name) -> None`: elimina el nodo y todos sus puntos. `KeyError` si no existe.
- `get_node(key) -> str`: nombre del nodo dueño de `key` (un `str`).
- `get_nodes(key, n) -> list[str]`: hasta `n` nodos **distintos** para réplicas / *failover*: se parte de la posición de `key`
  y se recorre el anillo en sentido horario recogiendo cada nodo la primera vez que aparece. El primer elemento es siempre
  `get_node(key)`. Si `n` es mayor que el número de nodos, devuelve todos los nodos (`len(...) == len(ring)`).
  `ValueError` si `n` no es un entero `>= 1`.
- Anillo vacío: `get_node` y `get_nodes` lanzan `EmptyRingError` (definida abajo, subclase de `LookupError`).
- `nodes() -> list[str]`: nombres de los nodos, en orden de alta. `len(ring)`: número de nodos (no de puntos).
  `name in ring`: si el nodo existe.

## Ejemplos
```python
ring = HashRing(["vllm-0", "vllm-1", "vllm-2"])             # vnodes=100
ring.get_node("You are a helpful assistant.")                # 'vllm-0'
ring.get_nodes("You are a helpful assistant.", 2)            # ['vllm-0', 'vllm-2']
ring.get_node("tenant-42/doc-7")                             # 'vllm-1'
ring.get_nodes("tenant-42/doc-7", 5)                         # ['vllm-1', 'vllm-0', 'vllm-2']  (solo hay 3 nodos)
ring.add_node("vllm-3")                                      # solo ~1/4 de las claves cambian de dueño, todas hacia 'vllm-3'
ring.remove_node("vllm-0"); "vllm-0" in ring                 # False
```

## Restricciones
- Solo biblioteca estándar (`hashlib`, `bisect`…). Hasta 100 nodos, `vnodes` hasta 1 000 (puntos totales hasta ~10^5) y 2·10^5 consultas.
- Las claves y los nombres de nodo son `str`.
- El resultado no puede depender del orden en que se añadieron los nodos ni del proceso (determinismo).

## Complejidad esperada
`get_node`: **O(log(N·V))** (búsqueda binaria sobre los puntos ordenados; `N` nodos, `V` nodos virtuales por nodo).
`add_node` / `remove_node`: **O(V log(N·V))** comparaciones (más el coste de insertar/borrar en una lista ordenada).
Un recorrido lineal del anillo por consulta, o reconstruirlo entero por cada consulta, pasan los casos pequeños pero fallan el test de rendimiento.

## Notas
- Con pocos puntos por nodo el reparto es muy desigual; con ~100 sale razonablemente equilibrado (la desviación baja como `1/sqrt(V)`).
- *Consistent Hashing with Bounded Loads* (Google) añade un tope de carga por nodo para evitar réplicas calientes: tema de seguimiento en la entrevista.
"""
from __future__ import annotations

from typing import Iterable


class EmptyRingError(LookupError):
    """Se consultó un anillo sin ningún nodo."""


class HashRing:
    def __init__(self, nodes: Iterable[str] = (), vnodes: int = 100) -> None:
        raise NotImplementedError

    def add_node(self, name: str, weight: int = 1) -> None:
        raise NotImplementedError

    def remove_node(self, name: str) -> None:
        raise NotImplementedError

    def get_node(self, key: str) -> str:
        raise NotImplementedError

    def get_nodes(self, key: str, n: int) -> list[str]:
        raise NotImplementedError

    def nodes(self) -> list[str]:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __contains__(self, name: object) -> bool:
        raise NotImplementedError
