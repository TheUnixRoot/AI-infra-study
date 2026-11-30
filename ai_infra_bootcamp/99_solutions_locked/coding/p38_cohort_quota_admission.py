"""p38 · Admisión con cuotas por equipo, préstamo y recuperación (solución de referencia)."""
from __future__ import annotations


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


class _Workload:
    __slots__ = ("name", "queue", "gpus", "priority", "seq", "admitted_seq")

    def __init__(self, name: str, queue: str, gpus: int, priority: int, seq: int) -> None:
        self.name, self.queue, self.gpus, self.priority, self.seq = name, queue, gpus, priority, seq
        self.admitted_seq = -1  # -1 = pendiente


class CohortScheduler:
    def __init__(self, nominal: dict[str, int], borrowing_limit: dict[str, int] | None = None) -> None:
        borrowing_limit = borrowing_limit or {}
        for q, n in nominal.items():
            if not _is_int(n) or n < 0:
                raise ValueError(f"nominal no válido para {q!r}: {n!r}")
        for q, b in borrowing_limit.items():
            if q not in nominal:
                raise ValueError(f"borrowing_limit de una cola desconocida: {q!r}")
            if not _is_int(b) or b < 0:
                raise ValueError(f"borrowing_limit no válido para {q!r}: {b!r}")
        self._nominal = dict(nominal)
        self._limit = dict(borrowing_limit)
        self._capacity = sum(nominal.values())
        self._usage = {q: 0 for q in nominal}
        self._total = 0
        self._wls: dict[str, _Workload] = {}
        self._pending: dict[str, None] = {}                       # conjunto de pendientes
        self._admitted: dict[str, dict[str, None]] = {q: {} for q in nominal}  # admitidas por cola
        self._seq = 0
        self._admit_seq = 0

    # ------------------------------------------------------------------ API pública
    def submit(self, wl: str, queue: str, gpus: int, priority: int = 0) -> None:
        if wl in self._wls:
            raise ValueError(f"la carga {wl!r} ya existe")
        if queue not in self._nominal:
            raise ValueError(f"cola desconocida: {queue!r}")
        if not _is_int(gpus) or gpus < 1:
            raise ValueError(f"gpus no válido: {gpus!r}")
        if not _is_int(priority):
            raise ValueError(f"priority no válida: {priority!r}")
        self._seq += 1
        self._wls[wl] = _Workload(wl, queue, gpus, priority, self._seq)
        self._pending[wl] = None

    def finish(self, wl: str) -> None:
        w = self._wls.pop(wl)  # KeyError si no existe
        if w.admitted_seq >= 0:
            self._release(w)
        else:
            del self._pending[wl]

    def usage(self, queue: str) -> int:
        return self._usage[queue]

    def state(self, wl: str) -> str:
        return "ADMITTED" if self._wls[wl].admitted_seq >= 0 else "PENDING"

    def schedule(self) -> list[tuple[str, str]]:
        events: list[tuple[str, str]] = []
        order = sorted((self._wls[n] for n in self._pending), key=lambda w: (-w.priority, w.seq))
        for w in order:
            if w.name not in self._pending:   # no puede pasar (nadie la toca en este ciclo), por claridad
                continue
            if self._fits(w):
                self._admit(w, events)
                continue
            if self._usage[w.queue] + w.gpus <= self._nominal[w.queue]:
                victims = self._pick_victims(w)
                if victims is not None:
                    for v in victims:
                        self._release(v)
                        self._pending[v.name] = None   # vuelve a pendiente, no se reconsidera en este ciclo
                        events.append(("preempt", v.name))
                    self._admit(w, events)
        return events

    # ------------------------------------------------------------------ internos
    def _fits(self, w: _Workload) -> bool:
        if self._total + w.gpus > self._capacity:
            return False
        limit = self._limit.get(w.queue)
        return limit is None or self._usage[w.queue] + w.gpus - self._nominal[w.queue] <= limit

    def _admit(self, w: _Workload, events: list) -> None:
        del self._pending[w.name]
        self._admit_seq += 1
        w.admitted_seq = self._admit_seq
        self._admitted[w.queue][w.name] = None
        self._usage[w.queue] += w.gpus
        self._total += w.gpus
        events.append(("admit", w.name))

    def _release(self, w: _Workload) -> None:
        del self._admitted[w.queue][w.name]
        self._usage[w.queue] -= w.gpus
        self._total -= w.gpus
        w.admitted_seq = -1

    def _pick_victims(self, w: _Workload) -> list[_Workload] | None:
        borrowing = [q for q in self._nominal if q != w.queue and self._usage[q] > self._nominal[q]]
        candidates = [self._wls[n] for q in borrowing for n in self._admitted[q]]
        candidates.sort(key=lambda v: (v.priority, -v.admitted_seq))
        sim_usage = {q: self._usage[q] for q in borrowing}
        need = self._total + w.gpus - self._capacity
        chosen: list[_Workload] = []
        for v in candidates:
            if need <= 0:
                break
            if sim_usage[v.queue] <= self._nominal[v.queue]:
                continue  # esa cola ya no está tomando prestado
            chosen.append(v)
            sim_usage[v.queue] -= v.gpus
            need -= v.gpus
        return chosen if need <= 0 else None
