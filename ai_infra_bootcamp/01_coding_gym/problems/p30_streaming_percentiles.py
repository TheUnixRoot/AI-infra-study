"""p30 · Parser streaming de logs con p50/p95/p99 en memoria O(1)

## Enunciado
Te pasan un **stream** de líneas mezcladas de un nodo de inferencia: el *access log* de nginx (delante de vLLM) y el log del
kernel (`dmesg`) con errores XID de la GPU. Puede tener cientos de millones de líneas: **no puedes guardarlas** ni guardar
todas las latencias. Implementa cuatro piezas:

**1. `parse_access_line(line) -> tuple[int, float] | None`**
nginx escribe con este `log_format` (el `combined` predefinido + el tiempo de petición):
```
log_format timed '$remote_addr - $remote_user [$time_local] "$request" $status $body_bytes_sent '
                 '"$http_referer" "$http_user_agent" rt=$request_time';
```
Devuelve `(status, request_time)` (`int`, `float` en segundos) si la línea **entera** tiene ese formato, o `None` si no.
- `$remote_addr` y `$remote_user` no tienen espacios (`$remote_user` es `-` si no hay usuario); `$time_local` va entre `[ ]`.
- Los tres campos entre comillas no contienen `"` (nginx escapa las comillas de los valores como `\\xXX`), pero sí espacios.
- `$status` son 3 dígitos; `$body_bytes_sent` son dígitos; `$request_time` es `dígitos.dígitos` (p. ej. `0.183`).
- Ignora un salto de línea final (`\\n` o `\\r\\n`).

**2. `parse_xid_line(line) -> tuple[str, int] | None`**
El driver NVIDIA escribe en el log del kernel líneas `NVRM: Xid (<pci>): <código>, <detalle>`. La documentación oficial
muestra el identificador PCI **con y sin** prefijo `PCI:`; antes puede haber cualquier prefijo (timestamp de `dmesg`,
cabecera de `journalctl`...):
```
[ 8123.456789] NVRM: Xid (PCI:0000:5a:00): 79, GPU has fallen off the bus.
[  412.000001] NVRM: Xid (0000:03:00): 14, Channel 00000001
```
Devuelve `(pci, código)`, con `pci` **sin** el prefijo `PCI:` y tal cual aparece (`"0000:5a:00"`), o `None` si la línea no
contiene un XID. El `pci` tiene la forma `dddd:dd:dd` (hexadecimal) con un `.f` opcional (`0000:5a:00.0`).
Tras el código va una coma o el final de la línea.

**3. `LatencyHistogram(bounds)`**: histograma de **cubetas fijas** (como un histograma de Prometheus).
- `bounds`: cotas superiores, estrictamente crecientes y `> 0`; si no, `ValueError`. Hay una cubeta más (`+Inf`).
- `add(value)`: `value >= 0` (si no, `ValueError`). Va a la **primera** cubeta con `value <= cota` (semántica `le`).
- `count` (int) y `max` (float o `None` si vacío): atributos o propiedades.
- `quantile(q)`: `q` en `[0, 1]` (si no, `ValueError`); `None` si está vacío. Con `rank = max(1, math.ceil(q * count))`,
  busca la primera cubeta cuyo **acumulado** de observaciones es `>= rank` y devuelve `min(cota de esa cubeta, max)`;
  si es la cubeta `+Inf`, devuelve `max`. (Nunca devuelve más que el máximo observado.)
- Memoria **O(número de cubetas)**: no puede crecer con el número de observaciones.

**4. `summarize(lines, bounds=DEFAULT_BOUNDS) -> dict`** recorre `lines` (cualquier iterable, **una sola pasada**) y devuelve:
```
{"lines": total de líneas leídas,
 "requests": líneas de access log válidas,
 "status": {"2xx": n, "5xx": n, ...}   # solo las clases que aparezcan (status // 100)
 "error_rate": peticiones 5xx / requests (0.0 si no hay peticiones),
 "latency": {"p50": ..., "p95": ..., "p99": ..., "max": ...}   # quantile(0.50/0.95/0.99) y max; None si no hay peticiones
 "xid": {código: n},                    # eventos XID por código
 "xid_gpus": {pci: n},                  # eventos XID por GPU
 "unparsed": líneas no vacías que no son ni access log ni XID}
```
Las líneas vacías (o solo espacios) cuentan en `lines` pero no en `unparsed`.

## Ejemplos
```python
parse_access_line('10.0.0.7 - - [29/Nov/2026:10:15:32 +0000] "POST /v1/completions HTTP/1.1" 200 5120 "-" '
                  '"python-httpx/0.27" rt=0.183\\n')            # → (200, 0.183)
parse_access_line('GET / 200')                                  # → None
parse_xid_line('[ 8123.456789] NVRM: Xid (PCI:0000:5a:00): 79, GPU has fallen off the bus.')   # → ("0000:5a:00", 79)

h = LatencyHistogram([0.01, 0.1, 1.0])
for v in (0.004, 0.05, 0.05, 0.6, 3.0): h.add(v)
h.quantile(0.5)   # rank 3 → cubeta 0.1 (acumulado 3) → 0.1
h.quantile(0.9)   # rank 5 → cubeta +Inf → max = 3.0
h.quantile(0.0)   # rank 1 → cubeta 0.01 → 0.01

lines = ['10.0.0.7 - - [29/Nov/2026:10:15:32 +0000] "POST /v1/completions HTTP/1.1" 200 5120 "-" "python-httpx/0.27" rt=0.183',
         '10.0.0.9 - - [29/Nov/2026:10:15:33 +0000] "POST /v1/completions HTTP/1.1" 503 197 "-" "curl/8.5.0" rt=0.004',
         '[ 8123.456789] NVRM: Xid (PCI:0000:5a:00): 79, GPU has fallen off the bus.',
         'kernel: eth0: link up', '']
summarize(lines, bounds=[0.01, 0.1, 1.0])
# → {"lines": 5, "requests": 2, "status": {"2xx": 1, "5xx": 1}, "error_rate": 0.5,
#    "latency": {"p50": 0.01, "p95": 0.183, "p99": 0.183, "max": 0.183},
#    "xid": {79: 1}, "xid_gpus": {"0000:5a:00": 1}, "unparsed": 1}
```

## Restricciones
- Solo stdlib (`re`, `math`, `bisect`...). Hasta ~300 000 líneas en el test de rendimiento.
- `DEFAULT_BOUNDS` (definido abajo) son cotas geométricas de 1 ms a ~30 s con razón `2 ** (1/8)`: el error relativo de un
  cuantil dentro de ese rango es como mucho ~9 %.

## Complejidad esperada
Tiempo **O(n)** (más O(log cubetas) por latencia), memoria **O(cubetas + GPUs y códigos XID distintos)**, independiente del
número de líneas. Guardar las latencias y ordenarlas al final da percentiles exactos, pero no cumple la memoria O(1) que se pide.
"""
from __future__ import annotations

from typing import Iterable

DEFAULT_BOUNDS: tuple[float, ...] = tuple(0.001 * 2 ** (i / 8) for i in range(120))


def parse_access_line(line: str) -> tuple[int, float] | None:
    raise NotImplementedError


def parse_xid_line(line: str) -> tuple[str, int] | None:
    raise NotImplementedError


class LatencyHistogram:
    def __init__(self, bounds: Iterable[float]) -> None:
        raise NotImplementedError

    def add(self, value: float) -> None:
        raise NotImplementedError

    def quantile(self, q: float) -> float | None:
        raise NotImplementedError


def summarize(lines: Iterable[str], bounds: Iterable[float] = DEFAULT_BOUNDS) -> dict:
    raise NotImplementedError
