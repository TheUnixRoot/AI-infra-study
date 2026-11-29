"""p29 · Mini Continuous Batching Scheduler

## Enunciado
Implementa un **simulador determinista** del planificador de un motor de inferencia tipo vLLM: *continuous batching*
(planificación por iteración), **chunked prefill**, KV-cache **paginada en bloques** y **preemption por recompute**.
El tiempo avanza en **pasos** (una iteración del modelo). No hay modelo real: solo cuentas de tokens y bloques.

**API**
- `Scheduler(max_tokens_per_step, max_seqs, num_kv_blocks, block_size)`
  - `max_tokens_per_step`: presupuesto de tokens que procesa un paso (decode + prefill).
  - `max_seqs`: máximo de secuencias en ejecución (`running`) a la vez.
  - `num_kv_blocks`, `block_size`: la KV-cache tiene `num_kv_blocks` bloques de `block_size` tokens.
  - Lanza `ValueError` si algún parámetro no es un `int` `>= 1` (un `bool` no vale) o si `max_tokens_per_step < max_seqs`.
- `run(requests: list[Request]) -> list[RequestResult]`: simula hasta que **todas** las peticiones terminan. Devuelve un
  resultado por petición, **en el mismo orden que `requests`**. Además deja en `self.trace` la lista de `StepTrace`
  (uno por paso simulado). Cada llamada a `run` es una simulación nueva e independiente (sobrescribe `trace`).
- `run` lanza `ValueError` (antes de simular nada) si hay `id` repetidos, si una petición tiene `arrival_step < 0`,
  `prompt_len < 1` o `max_new_tokens < 1`, o si una petición no cabe nunca en la caché:
  `ceil((prompt_len + max_new_tokens - 1) / block_size) > num_kv_blocks`.

**Estado de una petición**: `generated` (tokens de salida ya producidos), `computed` (tokens cuyo KV está calculado y
guardado), `blocks` (bloques de KV que tiene reservados) y su **objetivo de prefill** (ver admisión).

**Reglas de cada paso `t`** (en este orden; el presupuesto empieza en `max_tokens_per_step`):

0. **Llegadas.** Las peticiones con `arrival_step <= t` que aún no han llegado se añaden al **final** de la cola `waiting`,
   por `arrival_step` y, en empate, en el orden de la lista de entrada. Si no hay nada en `running` ni en `waiting`, el reloj
   **salta** directamente al `arrival_step` de la siguiente petición (esos pasos vacíos no aparecen en la traza).
1. **Decode.** Cada secuencia de `running` cuyo prefill está completo (`computed == objetivo`), **en orden de admisión**
   (la más antigua primero), procesa 1 token: gasta 1 de presupuesto, `computed += 1` y **produce un token** de salida.
   Si `computed` (antes de sumar) es múltiplo de `block_size`, ese token necesita **1 bloque nuevo**.
   Si no hay bloques libres → **preemption**: se expulsa la secuencia de `running` **admitida más recientemente** (puede ser
   ella misma): libera todos sus bloques, pierde su KV (`computed = 0`), **conserva `generated`**, suma 1 a sus
   `preemptions` y vuelve al **principio** de `waiting` (si se expulsan varias en el mismo paso, quedan al principio en su
   orden de admisión, la más antigua primero). Se repite hasta que haya un bloque libre o hasta expulsar a la propia
   secuencia (que entonces no hace decode en este paso).
2. **Prefill** con el presupuesto que quede:
   - a) **Continuar** los prefills a medias de `running`, en orden de admisión: cada una procesa
     `min(presupuesto, lo que le falta)` tokens.
   - b) **Admisión** (solo si en este paso **no** hubo ninguna preemption): mientras quede presupuesto `> 0`, haya cola y
     `len(running) < max_seqs`, se mira la **primera** de `waiting`. Su objetivo de prefill es `prompt_len + generated`
     (tras una preemption se recalcula también el KV de lo ya generado). Reserva de golpe `ceil(objetivo / block_size)`
     bloques; si no hay suficientes libres, **se para la admisión** (FCFS estricto: no se salta a la siguiente). Si caben,
     pasa al final de `running` y procesa `min(presupuesto, objetivo)` tokens.
   - Cuando una secuencia **completa** su prefill en este paso (sea en a o en b), **produce un token** de salida.
3. **Fin de paso.** Cada secuencia que produjo un token en este paso: `generated += 1`; si es su primer token,
   `first_token_step = t`; si `generated == max_new_tokens`, `finish_step = t`, libera todos sus bloques y sale de `running`.

**Traza** (`StepTrace` del paso `t`): `decode` = ids que hicieron decode (en orden); `prefill` = pares `(id, tokens)` en el
orden en que se procesaron (primero a, luego b); `preempted` = ids expulsados (en orden de expulsión); `finished` = ids que
terminaron (en orden de `running`); `used_blocks` = bloques ocupados **antes** de liberar los de las que terminan (tras admitir).

## Ejemplos
```python
s = Scheduler(max_tokens_per_step=8, max_seqs=2, num_kv_blocks=6, block_size=4)
s.run([Request(1, 0, 10, 3), Request(2, 0, 3, 2), Request(3, 1, 2, 1)])
# → [RequestResult(1, first_token_step=1, finish_step=3, preemptions=0),
#    RequestResult(2, first_token_step=1, finish_step=2, preemptions=0),
#    RequestResult(3, first_token_step=3, finish_step=3, preemptions=0)]
# s.trace:
# paso 0: decode=[]     prefill=[(1, 8)]          used_blocks=3   (1 reserva ceil(10/4)=3 bloques; se acaba el presupuesto)
# paso 1: decode=[]     prefill=[(1, 2), (2, 3)]  used_blocks=4   (1 y 2 completan prefill → primer token; 3 espera: max_seqs=2)
# paso 2: decode=[1, 2] prefill=[]                used_blocks=4   finished=[2]
# paso 3: decode=[1]    prefill=[(3, 2)]          used_blocks=4   finished=[1, 3]

s = Scheduler(max_tokens_per_step=16, max_seqs=3, num_kv_blocks=4, block_size=2)
s.run([Request(1, 0, 3, 3), Request(2, 0, 3, 3)])
# paso 0: prefill=[(1, 3), (2, 3)]  (2 bloques cada una, caché llena)
# paso 1: decode=[1, 2]             (computed 3 → 4: 3 no es múltiplo de 2, no piden bloque)
# paso 2: decode=[1] preempted=[2] finished=[1]   (1 necesita bloque: se expulsa a 2, la más reciente; sin admisión)
# paso 3: prefill=[(2, 5)] finished=[2]           (recompute de 3 de prompt + 2 generados = 5 tokens, 3 bloques)
# → RequestResult(2, first_token_step=0, finish_step=3, preemptions=1)
```

## Restricciones
- Hasta ~6 000 peticiones y ~9 000 pasos en el test de rendimiento. Todo entero, sin aleatoriedad ni reloj real.
- `Request`, `RequestResult` y `StepTrace` están definidos abajo (son datos del enunciado: úsalos tal cual).

## Complejidad esperada
**O(pasos × peticiones activas)** en tiempo (más ordenar las llegadas). Recorrer en cada paso **todas** las peticiones
(también las que aún no han llegado o ya terminaron) no pasa el test de rendimiento. Usa colas (`collections.deque`).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Request:
    id: int
    arrival_step: int
    prompt_len: int
    max_new_tokens: int


@dataclass
class RequestResult:
    id: int
    first_token_step: int
    finish_step: int
    preemptions: int


@dataclass
class StepTrace:
    step: int
    decode: list[int] = field(default_factory=list)
    prefill: list[tuple[int, int]] = field(default_factory=list)
    preempted: list[int] = field(default_factory=list)
    finished: list[int] = field(default_factory=list)
    used_blocks: int = 0


class Scheduler:
    def __init__(self, max_tokens_per_step: int, max_seqs: int, num_kv_blocks: int, block_size: int) -> None:
        raise NotImplementedError

    def run(self, requests: list[Request]) -> list[RequestResult]:
        raise NotImplementedError
