"""p30 · Parser streaming de logs con p50/p95/p99 en memoria O(1) — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

import math
import re
from bisect import bisect_left
from typing import Iterable

DEFAULT_BOUNDS: tuple[float, ...] = tuple(0.001 * 2 ** (i / 8) for i in range(120))

# log_format timed: combined + ' rt=$request_time'. Los campos entre comillas no contienen '"' (nginx los escapa como \xXX).
_ACCESS = re.compile(
    r'(?P<addr>\S+) - (?P<user>\S+) \[(?P<time>[^\]]+)\] "(?P<req>[^"]*)" (?P<status>\d{3}) (?P<bytes>\d+) '
    r'"(?P<ref>[^"]*)" "(?P<ua>[^"]*)" rt=(?P<rt>\d+\.\d+)'
)
_XID = re.compile(r"NVRM: Xid \((?:PCI:)?([0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}(?:\.[0-7])?)\): (\d+)(?:,|$)")


def parse_access_line(line: str) -> tuple[int, float] | None:
    m = _ACCESS.fullmatch(line.rstrip("\r\n"))
    if m is None:
        return None
    return int(m["status"]), float(m["rt"])


def parse_xid_line(line: str) -> tuple[str, int] | None:
    m = _XID.search(line.rstrip("\r\n"))
    if m is None:
        return None
    return m.group(1), int(m.group(2))


class LatencyHistogram:
    """Cubetas fijas con semántica `le` (Prometheus): memoria O(len(bounds)), independiente de las observaciones."""

    def __init__(self, bounds: Iterable[float]) -> None:
        b = [float(x) for x in bounds]
        if not b or b[0] <= 0 or any(x >= y for x, y in zip(b, b[1:])):
            raise ValueError("bounds debe ser no vacío, estrictamente creciente y > 0")
        self.bounds = b
        self.counts = [0] * (len(b) + 1)  # la última es +Inf
        self.count = 0
        self.max: float | None = None

    def add(self, value: float) -> None:
        if value < 0 or value != value:  # negativo o NaN
            raise ValueError(f"latencia inválida: {value!r}")
        self.counts[bisect_left(self.bounds, value)] += 1  # primera cota con value <= cota
        self.count += 1
        if self.max is None or value > self.max:
            self.max = value

    def quantile(self, q: float) -> float | None:
        if not 0 <= q <= 1:
            raise ValueError("q debe estar en [0, 1]")
        if self.count == 0:
            return None
        rank = max(1, math.ceil(q * self.count))
        acc = 0
        for i, c in enumerate(self.counts):
            acc += c
            if acc >= rank:
                return self.max if i == len(self.bounds) else min(self.bounds[i], self.max)
        return self.max  # inalcanzable: el acumulado final es count >= rank


def summarize(lines: Iterable[str], bounds: Iterable[float] = DEFAULT_BOUNDS) -> dict:
    hist = LatencyHistogram(bounds)
    total = unparsed = errors = 0
    status: dict[str, int] = {}
    xid: dict[int, int] = {}
    xid_gpus: dict[str, int] = {}
    for line in lines:  # una sola pasada; no se guarda ninguna línea
        total += 1
        if not line.strip():
            continue
        acc = parse_access_line(line)
        if acc is not None:
            code, rt = acc
            hist.add(rt)
            cls = f"{code // 100}xx"
            status[cls] = status.get(cls, 0) + 1
            errors += code >= 500
            continue
        ev = parse_xid_line(line)
        if ev is not None:
            pci, code = ev
            xid[code] = xid.get(code, 0) + 1
            xid_gpus[pci] = xid_gpus.get(pci, 0) + 1
            continue
        unparsed += 1
    n = hist.count
    latency = None
    if n:
        latency = {"p50": hist.quantile(0.50), "p95": hist.quantile(0.95), "p99": hist.quantile(0.99), "max": hist.max}
    return {"lines": total, "requests": n, "status": status, "error_rate": errors / n if n else 0.0,
            "latency": latency, "xid": xid, "xid_gpus": xid_gpus, "unparsed": unparsed}
