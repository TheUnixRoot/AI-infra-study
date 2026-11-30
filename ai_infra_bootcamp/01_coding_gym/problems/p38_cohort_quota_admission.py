"""p38 · Admisión con cuotas por equipo, préstamo y recuperación (estilo Kueue)

## Enunciado
Varios equipos comparten un pool de GPUs. Cada equipo tiene una cola con **cuota nominal** (`nominal[queue]` GPUs
garantizadas) y todas las colas forman una **cohorte**: la capacidad total es `sum(nominal.values())`. Una cola puede
**tomar prestada** cuota que otras no usan, hasta su `borrowing_limit` (GPUs por encima de su nominal; sin entrada = sin
límite). Cuando el dueño necesita su cuota, **la recupera** expulsando (preemption) cargas de las colas que están
tomando prestado. Es el modelo de ClusterQueue + cohorte de Kueue con `reclaimWithinCohort: Any`, simplificado a un recurso.

Implementa `CohortScheduler(nominal, borrowing_limit=None)`:

- **`submit(wl, queue, gpus, priority=0)`**: encola la carga `wl` (pendiente). `ValueError` si `wl` ya existe, si la cola
  no existe o si `gpus` no es un `int >= 1`. `priority` es un `int` (mayor = más prioritaria).
- **`finish(wl)`**: la carga termina (si estaba admitida) o se cancela (si estaba pendiente) y desaparece. `KeyError` si no existe.
- **`usage(queue) -> int`**: GPUs admitidas en esa cola. **`state(wl) -> str`**: `"PENDING"` o `"ADMITTED"` (`KeyError` si no existe).
- **`schedule() -> list[tuple[str, str]]`**: un ciclo de admisión. Devuelve los eventos `("admit", wl)` y `("preempt", wl)`
  en el orden en que ocurren.

**Reglas de `schedule()`**:
1. Recorre las cargas pendientes **al empezar la llamada**, por **prioridad descendente** y, a igualdad, por **orden de
   `submit`** (una carga expulsada conserva su puesto original). Una carga expulsada durante esta llamada no se reconsidera
   hasta la siguiente. Una carga que no se puede admitir **no bloquea** a las siguientes.
2. Para la carga `w` de la cola `q` con `g` GPUs, con `U` = uso total de la cohorte y `C` = capacidad total:
   - **Cabe** si `U + g <= C` y, además, `usage(q) + g - nominal[q] <= borrowing_limit[q]` (si `q` tiene límite).
     Si cabe, se admite: `("admit", w)`.
   - Si no cabe pero está **dentro de su nominal** (`usage(q) + g <= nominal[q]`), intenta **recuperar**:
     - Candidatas: cargas admitidas de **otras** colas que están tomando prestado (`usage > nominal`), ordenadas por
       **prioridad ascendente** y, a igualdad, la **admitida más recientemente** primero.
     - Recórrelas en ese orden simulando su expulsión: sáltate una candidata si su cola **ya no** está por encima de su
       nominal (con las expulsiones elegidas hasta ese momento); en otro caso elígela. Para en cuanto `U - liberado + g <= C`.
     - Si así se libera bastante, expulsa las elegidas (eventos `("preempt", v)` en el orden elegido; vuelven a pendientes)
       y admite `w`. Si no basta, **no expulses a nadie** y `w` sigue pendiente.
   - En otro caso, `w` sigue pendiente.

`borrowing_limit` solo puede tener colas que existan y valores `int >= 0`; `nominal`, valores `int >= 0` (`ValueError` si no).

## Ejemplos
```python
s = CohortScheduler({"team-a": 4, "team-b": 4})          # cohorte de 8 GPUs
s.submit("a1", "team-a", 6)                               # pide más que su nominal: tomará prestado 2
s.submit("b1", "team-b", 2)
s.schedule()       # → [("admit", "a1"), ("admit", "b1")]          uso: a=6, b=2
s.submit("b2", "team-b", 2)                               # dentro del nominal de b, pero la cohorte está llena
s.schedule()       # → [("preempt", "a1"), ("admit", "b2")]        b recupera su cuota
s.submit("a2", "team-a", 3)
s.schedule()       # → [("admit", "a2")]    a1 (6) va antes pero no cabe; no bloquea a a2
s.state("a1")      # → "PENDING"
s.usage("team-a")  # → 3

t = CohortScheduler({"x": 4, "y": 4}, borrowing_limit={"x": 1})
t.submit("big", "x", 6)
t.schedule()       # → []    6 - 4 = 2 GPUs prestadas > límite 1: nunca se admitirá
```

## Restricciones
- Hasta 200 colas, 50 000 cargas y miles de llamadas a `schedule()`. Mantén los usos por cola y el total **incrementales**
  (O(1) por consulta): recalcularlos sumando las cargas admitidas en cada comprobación es demasiado lento.

## Complejidad esperada
`schedule()`: O(P log P) para ordenar las P pendientes, más O(A log A) por cada recuperación (A = admitidas candidatas).
`submit`, `finish`, `usage` y `state`: O(1).

## Notas
En Kueue real hay más recursos y *flavors*, preemption dentro de la propia cola por prioridad
(`withinClusterQueue`), `reclaimWithinCohort: Never | LowerPriority | Any` y *fair sharing*. El esqueleto es este.
"""
from __future__ import annotations


class CohortScheduler:
    def __init__(self, nominal: dict[str, int], borrowing_limit: dict[str, int] | None = None) -> None:
        raise NotImplementedError

    def submit(self, wl: str, queue: str, gpus: int, priority: int = 0) -> None:
        raise NotImplementedError

    def finish(self, wl: str) -> None:
        raise NotImplementedError

    def usage(self, queue: str) -> int:
        raise NotImplementedError

    def state(self, wl: str) -> str:
        raise NotImplementedError

    def schedule(self) -> list[tuple[str, str]]:
        raise NotImplementedError
