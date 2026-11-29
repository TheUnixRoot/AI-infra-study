"""p27 · LRU Cache con TTL y métricas de hit-rate

## Enunciado
Tu servicio de inferencia cachea resultados caros (embeddings, respuestas de un modelo, metadatos de adaptadores LoRA…).
La caché debe tener **capacidad fija** (expulsa la entrada *menos recientemente usada*), **caducidad por TTL** y
**métricas** para medir si merece la pena. Implementa `LRUCacheTTL(capacity, ttl=None, time_fn=time.monotonic)`;
`time_fn()` devuelve segundos (`float`) y se inyecta para poder probar sin esperar. **Cada operación lee el reloj una sola vez.**

### Parámetros
- `capacity`: entero `>= 1` (si no: `ValueError`).
- `ttl`: TTL **por defecto** en segundos: `None` = las entradas no caducan; si no, un número `> 0`
  (`math.inf` también vale y equivale a «no caduca»). Cualquier otro valor (`0`, negativos, `NaN`): `ValueError`.

### Operaciones
- `put(key, value, ttl=None) -> None`: guarda la entrada con caducidad en `ahora + ttl_efectivo`, donde `ttl_efectivo` es el
  argumento `ttl` si no es `None` (mismo criterio de validez: `> 0` o `math.inf`; si no, `ValueError` **sin modificar** la caché)
  y, si es `None`, el TTL por defecto de la caché.
  - Si la clave ya existía (viva **o** caducada), se reemplaza el valor, se **reinicia el TTL** y pasa a ser la más reciente.
  - Si la clave es nueva y la caché está llena (`len(cache) == capacity`), antes de insertar se expulsa la entrada menos
    recientemente usada, **aunque ya hubiera caducado** (no se recorre la caché buscando caducadas).
- `get(key, default=None)`: devuelve el valor si la clave está **viva**; si no, `default`.
  - Hit: cuenta un *hit*, la entrada pasa a ser la más reciente y **su TTL NO se refresca** (la caducidad la fija `put`).
  - Clave ausente: cuenta un *miss*.
  - Clave presente pero **caducada** (`ahora >= caducidad`; en el instante exacto del TTL ya está caducada): se elimina,
    cuenta un *miss* **y** una *expiration*, y devuelve `default`.
- `delete(key) -> bool`: elimina la clave. Devuelve `True` solo si estaba **viva**; `False` si no existía o ya estaba caducada
  (en ese último caso la entrada se elimina igualmente y cuenta como *expiration*). No toca *hits* ni *misses*.
- `key in cache`: `True` solo si la clave está viva. Es una consulta **pura**: no cambia la recencia, ni los contadores, ni elimina nada.
- `len(cache)`: número de entradas almacenadas, **incluidas** las caducadas que aún no se han retirado (expiración perezosa; O(1)).
- `purge_expired() -> int`: elimina todas las entradas caducadas, suma cada una a *expirations* y devuelve cuántas eran.
- `stats() -> dict`: una **copia** con exactamente estas claves: `hits`, `misses`, `evictions`, `expirations` (enteros) y
  `hit_rate = hits / (hits + misses)` (`0.0` si todavía no hubo ningún `get`). Solo `get` cuenta hits/misses (`put`, `in` y `delete` no).

### Regla única para *evictions* y *expirations*
Toda entrada que **sale de la caché sin que el usuario la borre estando viva** se cuenta exactamente una vez:
- como **expiration** si en ese instante ya estaba caducada (da igual qué operación la encuentre: `get`, `put`, `delete`,
  expulsión por capacidad o `purge_expired`);
- como **eviction** si estaba viva y se expulsó por falta de espacio.
Un `put` sobre una clave existente y viva no elimina nada: solo actualiza. `delete` sobre una clave viva no cuenta nada.

## Ejemplos
```python
clock = FakeClock()
cache = LRUCacheTTL(capacity=2, ttl=10, time_fn=clock)
cache.put("a", 1); cache.put("b", 2)
cache.get("a")              # 1      hit; ahora "a" es la más reciente
cache.put("c", 3)           # expulsa "b" (la menos reciente): evictions = 1
cache.get("b")              # None   miss (ausente)
clock.advance(10)           # t=10: "a" y "c" caducan justo ahora (guardadas en t=0 con ttl=10)
cache.get("a")              # None   miss + expiration
len(cache)                  # 1      "c" está caducada pero aún almacenada
cache.purge_expired()       # 1
cache.stats()               # {"hits": 1, "misses": 2, "evictions": 1, "expirations": 2, "hit_rate": 1/3}

clock = FakeClock()
cache = LRUCacheTTL(capacity=2, ttl=10, time_fn=clock)
cache.put("x", 1, ttl=2); cache.put("y", 2, ttl=math.inf); cache.put("z", 3)   # TTL por entrada
clock.advance(2)
("x" in cache, "y" in cache, "z" in cache)   # (False, True, True)
```

## Restricciones
- Solo biblioteca estándar. Las claves son cualquier objeto hashable; los valores pueden ser cualquier objeto (incluido `None`).
- Hasta 5·10^5 operaciones y capacidades de hasta 10^5.
- No hace falta que sea thread-safe.

## Complejidad esperada
`get`, `put`, `delete`, `in` y `len`: **O(1)** (medio). `purge_expired`: O(n). Memoria O(capacity).
Una lista para llevar la recencia, o recorrer toda la caché en cada operación para limpiar caducadas, pasan los casos
pequeños pero fallan el test de rendimiento.
"""
from __future__ import annotations

import math  # noqa: F401 - `math.inf` forma parte de la API (TTL «infinito»)
import time
from typing import Any, Callable, Hashable


class LRUCacheTTL:
    def __init__(self, capacity: int, ttl: float | None = None, time_fn: Callable[[], float] = time.monotonic) -> None:
        raise NotImplementedError

    def get(self, key: Hashable, default: Any = None) -> Any:
        raise NotImplementedError

    def put(self, key: Hashable, value: Any, ttl: float | None = None) -> None:
        raise NotImplementedError

    def delete(self, key: Hashable) -> bool:
        raise NotImplementedError

    def purge_expired(self) -> int:
        raise NotImplementedError

    def stats(self) -> dict[str, float]:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __contains__(self, key: Hashable) -> bool:
        raise NotImplementedError
