"""p26 · Token Bucket y Sliding Window Rate Limiter (thread-safe)

## Enunciado
El gateway de inferencia de tu plataforma de AI Cloud debe proteger a los backends (vLLM, Triton…) de clientes
ruidosos. Implementa dos limitadores de tasa **thread-safe**. Ambos reciben el reloj por parámetro
(`time_fn`, por defecto `time.monotonic`) para poder probarlos sin esperar; `time_fn()` devuelve segundos (`float`).

### 1. `TokenBucket(rate, capacity, time_fn=time.monotonic)`
Cubo de fichas (el algoritmo de `local_rate_limit` de Envoy): admite ráfagas de hasta `capacity` peticiones y
una tasa sostenida de `rate` por segundo.
- `rate`: fichas que se recargan **por segundo**; `capacity`: fichas máximas. Ambos deben ser números finitos `> 0`,
  si no: `ValueError`. El cubo **nace lleno** (`capacity` fichas).
- Recarga continua y **fraccional** (sin redondear): al atender cualquier llamada, primero
  `fichas = min(capacity, fichas + (ahora - marca_anterior) * rate)` y `marca_anterior = ahora`.
- `try_acquire(tokens=1) -> bool`: si hay `fichas >= tokens` las consume y devuelve `True`; si no, **no consume nada**
  y devuelve `False`.
- `retry_after(tokens=1) -> float`: segundos que faltan hasta tener `tokens` fichas (`0.0` si ya las hay).
  Es de solo lectura: no consume fichas (sí actualiza la recarga, como cualquier llamada).
- `tokens` debe cumplir `0 < tokens <= capacity` (puede ser fraccional). Si no, `ValueError` en **ambos** métodos
  (una petición mayor que la capacidad no se podría atender nunca).
- **El reloj no retrocede:** si `time_fn()` devuelve un valor menor o igual que la última marca, se considera que no
  ha pasado tiempo y la marca **no se mueve hacia atrás** (si retrocediera, el mismo intervalo se recargaría dos veces).

### 2. `SlidingWindowLimiter(limit, window, time_fn=time.monotonic)`
Ventana deslizante **por clave** (log de timestamps): como mucho `limit` peticiones **admitidas** por clave en
cualquier intervalo de `window` segundos.
- `limit`: entero `>= 1`; `window`: número finito `> 0`. Si no: `ValueError`.
- `allow(key) -> bool` (`key` es cualquier objeto hashable): descarta de esa clave las peticiones admitidas que ya
  salieron de la ventana y admite la nueva (`True`) solo si quedan menos de `limit`; si no, `False`.
- **Borde exacto:** una petición admitida en el instante `t` deja de contar justo en `t + window`
  (la ventana es `(ahora - window, ahora]`: en `ahora - t == window` ya no cuenta).
- Las peticiones **rechazadas no se registran** (no alargan el castigo del cliente).
- Las claves son independientes entre sí.
- Igual que antes, el reloj **no retrocede**: usa el mayor instante visto hasta ahora (entre todas las claves).
- **Sin fugas de memoria.** Con claves efímeras (IPs, API keys de un solo uso…) el diccionario no puede crecer sin
  límite. Se pide:
  - `cleanup() -> int`: elimina ahora mismo todas las claves sin peticiones vivas y devuelve cuántas eliminó.
  - `len(limiter)`: número de claves almacenadas en este momento (incluidas las ya caducadas que aún no se han barrido).
  - Limpieza automática: `allow` debe invocar internamente esa limpieza cuando hayan pasado al menos `window`
    segundos desde la última limpieza (o desde la creación del limitador). Así, tras cualquier `allow` en el instante `t`,
    no queda almacenada ninguna clave cuya última petición admitida sea `<= t - 2 * window`.
    El coste del barrido debe amortizarse: **O(1) amortizado por `allow`**.

### Concurrencia
Ambas clases se usan desde muchos hilos a la vez (y `time_fn` puede llamarse desde varios hilos). Bajo contención no se
puede admitir nunca más de lo que permite el algoritmo: p. ej. un `TokenBucket` con `rate` casi 0 y `capacity=1000`
atacado por 8 hilos admite **exactamente** 1000 peticiones en total.

## Ejemplos
```python
clock = FakeClock()                       # FakeClock() empieza en t=0; clock.advance(dt) avanza dt segundos
tb = TokenBucket(rate=2, capacity=4, time_fn=clock)
[tb.try_acquire() for _ in range(5)]      # [True, True, True, True, False]   ráfaga inicial de 4
tb.retry_after()                          # 0.5      (1 ficha a 2 fichas/s)
clock.advance(0.25); tb.try_acquire()     # False    (solo 0.5 fichas: no consume nada)
clock.advance(0.25); tb.try_acquire()     # True     (ya hay 1.0)
tb.retry_after(3)                         # 1.5

clock = FakeClock()
sw = SlidingWindowLimiter(limit=2, window=10, time_fn=clock)
sw.allow("a")                             # True    (t=0)
clock.advance(1);   sw.allow("a")         # True    (t=1)
clock.advance(8.5); sw.allow("a")         # False   (t=9.5: dos peticiones vivas)
sw.allow("b")                             # True    (otra clave)
clock.advance(0.5); sw.allow("a")         # True    (t=10: la de t=0 sale justo en el borde)
```

## Restricciones
- Solo biblioteca estándar. Cada llamada lee el reloj una vez como mucho.
- Las firmas de abajo son el contrato: nombres, parámetros por defecto y excepciones exactos.
- Hasta 10^5 claves distintas y `limit` hasta 10^4.

## Complejidad esperada
`TokenBucket`: **O(1)** tiempo y memoria por petición. `SlidingWindowLimiter`: **O(1) amortizado** por `allow`, memoria
O(`limit`) por clave activa. Una limpieza que recorre todas las claves en cada petición, o un escaneo lineal de la lista de
timestamps, pasan los casos pequeños pero fallan el test de rendimiento.

## Notas
- Un `TokenBucket` modela *ráfaga + tasa sostenida*; el `limit_req` de nginx es un *leaky bucket* (suaviza en vez de permitir ráfagas).
- Piensa qué ocurre si dos hilos pasan a la vez por «recargar -> comprobar -> consumir»: tiene que ser atómico.
"""
from __future__ import annotations

import time
from typing import Callable, Hashable


class TokenBucket:
    def __init__(self, rate: float, capacity: float, time_fn: Callable[[], float] = time.monotonic) -> None:
        raise NotImplementedError

    def try_acquire(self, tokens: float = 1) -> bool:
        raise NotImplementedError

    def retry_after(self, tokens: float = 1) -> float:
        raise NotImplementedError


class SlidingWindowLimiter:
    def __init__(self, limit: int, window: float, time_fn: Callable[[], float] = time.monotonic) -> None:
        raise NotImplementedError

    def allow(self, key: Hashable) -> bool:
        raise NotImplementedError

    def cleanup(self) -> int:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError
