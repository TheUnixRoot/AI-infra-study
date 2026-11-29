"""p29 · Mini Continuous Batching Scheduler — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

from collections import deque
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


class _Seq:
    """Estado mutable de un request dentro de la simulación."""

    __slots__ = ("req", "generated", "computed", "target", "blocks", "running", "emitted",
                 "preemptions", "first_token_step", "finish_step")

    def __init__(self, req: Request) -> None:
        self.req = req
        self.generated = 0  # tokens de salida producidos (se conservan al ser expulsado)
        self.computed = 0  # tokens con KV calculado
        self.target = 0  # tokens a pre-llenar en la admisión actual: prompt_len + generated
        self.blocks = 0  # bloques de KV retenidos
        self.running = False
        self.emitted = False  # ¿produce un token de salida en el paso actual?
        self.preemptions = 0
        self.first_token_step = -1
        self.finish_step = -1


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


class Scheduler:
    """Simulador determinista de *continuous batching* con chunked prefill, KV-cache paginada y preemption por recompute."""

    def __init__(self, max_tokens_per_step: int, max_seqs: int, num_kv_blocks: int, block_size: int) -> None:
        for name, value in (("max_tokens_per_step", max_tokens_per_step), ("max_seqs", max_seqs),
                            ("num_kv_blocks", num_kv_blocks), ("block_size", block_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} debe ser un entero >= 1 (recibido {value!r})")
        if max_tokens_per_step < max_seqs:
            raise ValueError("max_tokens_per_step debe ser >= max_seqs (cada secuencia en decode consume 1 token)")
        self.max_tokens_per_step = max_tokens_per_step
        self.max_seqs = max_seqs
        self.num_kv_blocks = num_kv_blocks
        self.block_size = block_size
        self.trace: list[StepTrace] = []

    # ------------------------------------------------------------------ validación
    def _validate(self, requests: list[Request]) -> None:
        seen: set[int] = set()
        for r in requests:
            if r.id in seen:
                raise ValueError(f"id duplicado: {r.id}")
            seen.add(r.id)
            if r.arrival_step < 0 or r.prompt_len < 1 or r.max_new_tokens < 1:
                raise ValueError(f"request {r.id}: arrival_step >= 0, prompt_len >= 1 y max_new_tokens >= 1")
            peak = _ceil_div(r.prompt_len + r.max_new_tokens - 1, self.block_size)  # máximo de bloques durante su vida
            if peak > self.num_kv_blocks:
                raise ValueError(f"request {r.id} necesita {peak} bloques de KV y solo hay {self.num_kv_blocks}")

    # ------------------------------------------------------------------ simulación
    def run(self, requests: list[Request]) -> list[RequestResult]:
        self._validate(requests)
        bs = self.block_size
        seqs = [_Seq(r) for r in requests]
        pending = deque(sorted(seqs, key=lambda s: s.req.arrival_step))  # sorted es estable: empata por orden de entrada
        waiting: deque[_Seq] = deque()
        running: list[_Seq] = []
        free = self.num_kv_blocks
        remaining = len(seqs)
        step = 0
        trace: list[StepTrace] = []

        while remaining:
            if not running and not waiting:  # sin trabajo: los pasos ociosos pasan sin coste
                step = max(step, pending[0].req.arrival_step)
            while pending and pending[0].req.arrival_step <= step:
                waiting.append(pending.popleft())

            tr = StepTrace(step)
            budget = self.max_tokens_per_step

            # 1) decode: 1 token por secuencia ya pre-llenada, de la más antigua a la más reciente
            for s in list(running):
                if not s.running or s.computed < s.target:
                    continue  # ya expulsada en este paso, o todavía en prefill
                need = 1 if s.computed % bs == 0 else 0  # el nuevo token abre un bloque nuevo
                while need > free:
                    victim = running.pop()  # la más reciente (puede ser la propia `s`)
                    free += victim.blocks
                    victim.blocks = victim.computed = 0
                    victim.running = False
                    victim.preemptions += 1
                    waiting.appendleft(victim)
                    tr.preempted.append(victim.req.id)
                    if victim is s:
                        break
                if not s.running:
                    continue
                free -= need
                s.blocks += need
                s.computed += 1
                s.emitted = True
                tr.decode.append(s.req.id)
                budget -= 1

            # 2a) prefill: continuar los prefills a medias (en orden de `running`)
            for s in running:
                if budget == 0:
                    break
                if s.computed < s.target:
                    n = min(budget, s.target - s.computed)
                    s.computed += n
                    budget -= n
                    tr.prefill.append((s.req.id, n))
                    if s.computed == s.target:
                        s.emitted = True  # el último chunk del prefill muestrea el primer token nuevo

            # 2b) admisión FCFS estricta (sin saltarse al primero de la cola); nada si hubo preemption en este paso
            if not tr.preempted:
                while budget > 0 and waiting and len(running) < self.max_seqs:
                    s = waiting[0]
                    target = s.req.prompt_len + s.generated
                    need = _ceil_div(target, bs)
                    if need > free:
                        break
                    waiting.popleft()
                    free -= need
                    s.blocks, s.target, s.running = need, target, True
                    running.append(s)
                    n = min(budget, target)
                    s.computed = n
                    budget -= n
                    tr.prefill.append((s.req.id, n))
                    if n == target:
                        s.emitted = True

            tr.used_blocks = self.num_kv_blocks - free

            # 3) fin de paso: se emiten los tokens, se anotan primer token / fin y se liberan los bloques
            alive: list[_Seq] = []
            for s in running:
                if s.emitted:
                    s.emitted = False
                    s.generated += 1
                    if s.generated == 1:
                        s.first_token_step = step
                    if s.generated == s.req.max_new_tokens:
                        s.finish_step = step
                        free += s.blocks
                        s.blocks = 0
                        s.running = False
                        tr.finished.append(s.req.id)
                        remaining -= 1
                        continue
                alive.append(s)
            running = alive
            trace.append(tr)
            step += 1

        self.trace = trace
        return [RequestResult(s.req.id, s.first_token_step, s.finish_step, s.preemptions) for s in seqs]
