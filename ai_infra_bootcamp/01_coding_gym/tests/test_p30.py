import math
import random
import sys
import unittest

from _gym import IS_PYODIDE, GymTestCase

OK_LINE = ('10.0.0.7 - - [29/Nov/2026:10:15:32 +0000] "POST /v1/completions HTTP/1.1" 200 5120 "-" '
           '"python-httpx/0.27" rt=0.183')
ERR_LINE = '10.0.0.9 - - [29/Nov/2026:10:15:33 +0000] "POST /v1/completions HTTP/1.1" 503 197 "-" "curl/8.5.0" rt=0.004'
XID_LINE = "[ 8123.456789] NVRM: Xid (PCI:0000:5a:00): 79, GPU has fallen off the bus."


def access(status, rt, ua="bench/1.0", ip="10.1.2.3"):
    return f'{ip} - - [29/Nov/2026:10:00:00 +0000] "POST /v1/chat/completions HTTP/1.1" {status} 812 "-" "{ua}" rt={rt:.3f}'


def exact_quantile(values, q):
    """Nearest-rank exacto (para medir el error del histograma)."""
    s = sorted(values)
    return s[max(1, math.ceil(q * len(s))) - 1]


def deep_size(obj):
    """Tamaño aproximado de los atributos de un objeto (contenedores incluidos, un nivel)."""
    total = 0
    for v in vars(obj).values():
        total += sys.getsizeof(v)
        if isinstance(v, (list, tuple, set, dict)):
            total += sum(sys.getsizeof(x) for x in (v.values() if isinstance(v, dict) else v))
    return total


class TestStreamingPercentiles(GymTestCase):
    PROBLEM = "p30_streaming_percentiles"

    def test_01_parse_access_line(self):
        """Líneas de access log válidas: (status, request_time), con o sin salto de línea final."""
        self.expect(self.m.parse_access_line(OK_LINE + "\n"), (200, 0.183), line=OK_LINE)
        self.expect(self.m.parse_access_line(ERR_LINE), (503, 0.004), line=ERR_LINE)
        self.expect(self.m.parse_access_line(access(429, 12.5) + "\r\n"), (429, 12.5), line="429 con \\r\\n")
        line = ('192.168.1.20 - alice [01/Jan/2027:00:00:01 +0100] "GET /metrics HTTP/1.1" 200 0 '
                '"https://grafana.local/d/x?a=1 b" "Mozilla/5.0 (X11; Linux x86_64) \\x22quoted\\x22" rt=0.000')
        self.expect(self.m.parse_access_line(line), (200, 0.0), line=line)

    def test_02_parse_access_line_rechaza_lo_que_no_encaja(self):
        """Devuelve None si la línea no tiene exactamente el formato (sin rt, status raro, truncada, basura...)."""
        bad = [
            "", "GET / 200", OK_LINE.replace(" rt=0.183", ""), OK_LINE.replace(" 200 ", " 20 "),
            OK_LINE.replace(" 200 ", " 2000 "), OK_LINE.replace(" 5120 ", " - "), OK_LINE[:60],
            OK_LINE.replace("rt=0.183", "rt=-"), OK_LINE + " extra", "x" + OK_LINE.replace("10.0.0.7 ", "10.0.0.7  "),
            XID_LINE,
        ]
        for line in bad:
            self.expect(self.m.parse_access_line(line), None, line=line)

    def test_03_parse_xid_line(self):
        """Las dos formas de la documentación (con y sin `PCI:`), con prefijos de dmesg/journalctl."""
        cases = [
            (XID_LINE, ("0000:5a:00", 79)),
            ("[  412.000001] NVRM: Xid (0000:03:00): 14, Channel 00000001", ("0000:03:00", 14)),
            ("Nov 29 10:00:00 gpu-node-7 kernel: NVRM: Xid (PCI:0000:B3:00): 48, pid=1234, DBE (0x1,0x2)", ("0000:B3:00", 48)),
            ("NVRM: Xid (PCI:0000:1a:00.0): 94, pid='<unknown>', Contained ECC error.", ("0000:1a:00.0", 94)),
            ("NVRM: Xid (0000:9c:00): 63\n", ("0000:9c:00", 63)),
        ]
        for line, expected in cases:
            self.expect(self.m.parse_xid_line(line), expected, line=line)

    def test_04_parse_xid_line_ignora_otras_lineas(self):
        """Líneas del driver o del kernel que no son un XID devuelven None."""
        for line in ["NVRM: GPU at 0000:03:00: GPU-b850f46d-d5ea-c752-ddf3-c4453e44d3f7",
                     "NVRM: loading NVIDIA UNIX x86_64 Kernel Module", "NVRM: Xid (PCI:zzzz:5a:00): 79, x",
                     "NVRM: Xid (PCI:0000:5a:00): seventy-nine", "NVRM: Xid (PCI:0000:5a:00): 79x, x", OK_LINE, ""]:
            self.expect(self.m.parse_xid_line(line), None, line=line)

    def test_05_histograma_validacion(self):
        """bounds vacíos, no crecientes o <= 0, latencias negativas y q fuera de [0, 1] lanzan ValueError."""
        H = self.m.LatencyHistogram
        for b in ([], [0.0, 1.0], [-1.0, 1.0], [0.1, 0.1], [1.0, 0.5]):
            with self.assertRaises(ValueError, msg=f"LatencyHistogram({b}) debería lanzar ValueError"):
                H(b)
        h = H([0.1, 1.0])
        with self.assertRaises(ValueError):
            h.add(-0.001)
        h.add(0.5)
        for q in (-0.1, 1.01):
            with self.assertRaises(ValueError, msg=f"quantile({q}) debería lanzar ValueError"):
                h.quantile(q)

    def test_06_histograma_ejemplo_y_semantica_le(self):
        """Ejemplo del enunciado; una latencia igual a la cota va a esa cubeta; vacío → None."""
        h = self.m.LatencyHistogram([0.01, 0.1, 1.0])
        self.expect((h.count, h.max, h.quantile(0.5)), (0, None, None), estado="histograma vacío")
        for v in (0.004, 0.05, 0.05, 0.6, 3.0):
            h.add(v)
        self.expect(h.count, 5)
        self.expect(h.max, 3.0)
        self.expect(h.quantile(0.5), 0.1, q=0.5)
        self.expect(h.quantile(0.9), 3.0, q=0.9)
        self.expect(h.quantile(0.0), 0.01, q=0.0)
        self.expect(h.quantile(0.6), 0.1, q=0.6)  # rank 3
        self.expect(h.quantile(0.61), 1.0, q=0.61)  # rank 4
        g = self.m.LatencyHistogram([0.1, 1.0])
        for v in (0.1, 0.1, 1.0):
            g.add(v)
        self.expect(g.quantile(0.5), 0.1, valores=[0.1, 0.1, 1.0], q=0.5)
        self.expect(g.quantile(1.0), 1.0, valores=[0.1, 0.1, 1.0], q=1.0)

    def test_07_nunca_supera_el_maximo(self):
        """Si todas las latencias son pequeñas, el cuantil es el máximo observado, no la cota de la cubeta."""
        h = self.m.LatencyHistogram([1.0, 10.0])
        for v in (0.2, 0.3, 0.25):
            h.add(v)
        self.expect(h.quantile(0.99), 0.3, valores=[0.2, 0.3, 0.25], q=0.99)
        self.expect(h.quantile(0.0), 0.3, valores=[0.2, 0.3, 0.25], q=0.0)

    def test_08_error_relativo_con_default_bounds(self):
        """Con DEFAULT_BOUNDS el p50/p95/p99 está a menos de un ~9 % del percentil exacto."""
        rng = random.Random(3030)
        values = [min(25.0, rng.lognormvariate(-2.5, 1.2)) + 0.001 for _ in range(20_000)]
        h = self.m.LatencyHistogram(self.m.DEFAULT_BOUNDS)
        for v in values:
            h.add(v)
        for q in (0.5, 0.95, 0.99):
            exact, approx = exact_quantile(values, q), h.quantile(q)
            self.assertTrue(exact <= approx <= exact * 2 ** (1 / 8) + 1e-12,
                            f"q={q}: exacto {exact:.5f}, histograma {approx:.5f} (debe ser >= exacto y < +9 %)")

    def test_09_summarize_ejemplo_del_enunciado(self):
        """El ejemplo completo del enunciado."""
        lines = [OK_LINE, ERR_LINE, XID_LINE, "kernel: eth0: link up", ""]
        expected = {"lines": 5, "requests": 2, "status": {"2xx": 1, "5xx": 1}, "error_rate": 0.5,
                    "latency": {"p50": 0.01, "p95": 0.183, "p99": 0.183, "max": 0.183},
                    "xid": {79: 1}, "xid_gpus": {"0000:5a:00": 1}, "unparsed": 1}
        self.expect(self.m.summarize(lines, bounds=[0.01, 0.1, 1.0]), expected, lines="ejemplo del enunciado")

    def test_10_summarize_sin_peticiones_y_vacio(self):
        """Sin access logs: latency None y error_rate 0.0; entrada vacía; las líneas en blanco no son unparsed."""
        empty = {"lines": 0, "requests": 0, "status": {}, "error_rate": 0.0, "latency": None,
                 "xid": {}, "xid_gpus": {}, "unparsed": 0}
        self.expect(self.m.summarize([]), empty, lines=[])
        res = self.m.summarize([XID_LINE, "NVRM: Xid (0000:03:00): 14, Channel 00000001", XID_LINE, "   ", "\n", "ruido"])
        expected = {"lines": 6, "requests": 0, "status": {}, "error_rate": 0.0, "latency": None,
                    "xid": {79: 2, 14: 1}, "xid_gpus": {"0000:5a:00": 2, "0000:03:00": 1}, "unparsed": 1}
        self.expect(res, expected, lines="solo XID, blancos y ruido")

    def test_11_summarize_mezcla_realista(self):
        """Mezcla de clases de status, XID de varias GPUs y basura: conteos y tasa de error exactos."""
        rng = random.Random(3011)
        lines, n5, gpus = [], 0, {}
        for i in range(2000):
            r = rng.random()
            if r < 0.8:
                st = rng.choice([200, 200, 200, 201, 304, 404, 429, 500, 503])
                n5 += st >= 500
                lines.append(access(st, rng.uniform(0.002, 2.0)) + "\n")
            elif r < 0.9:
                pci = f"0000:{rng.choice(['1a', '3b', '5a', 'b3'])}:00"
                gpus[pci] = gpus.get(pci, 0) + 1
                lines.append(f"[{i}.000000] NVRM: Xid (PCI:{pci}): {rng.choice([31, 79])}, pid=1\n")
            else:
                lines.append(f"ruido {i}\n")
        res = self.m.summarize(lines)
        req = sum(res["status"].values())
        self.expect(res["requests"], req, detalle="requests == suma de status")
        self.expect(res["error_rate"], n5 / req, detalle="error_rate")
        self.expect(res["xid_gpus"], gpus, detalle="xid_gpus")
        self.expect(res["lines"], 2000)
        self.expect(res["requests"] + sum(res["xid"].values()) + res["unparsed"], 2000, detalle="clasificación de líneas")
        self.assertLessEqual(res["latency"]["p50"], res["latency"]["p95"])
        self.assertLessEqual(res["latency"]["p95"], res["latency"]["p99"])
        self.assertLessEqual(res["latency"]["p99"], res["latency"]["max"])

    def test_12_una_sola_pasada_sobre_un_iterador(self):
        """`lines` puede ser un generador (una sola pasada): no se puede usar len(), índices ni recorrerlo dos veces."""
        def gen():
            yield OK_LINE
            yield ERR_LINE
            yield XID_LINE
        res = self.m.summarize(gen(), bounds=[0.01, 0.1, 1.0])
        self.expect((res["requests"], res["xid"], res["lines"]), (2, {79: 1}, 3), lines="generador")

    def test_13_el_histograma_no_crece_con_las_observaciones(self):
        """La memoria del histograma es O(cubetas): no crece al añadir 50 000 latencias más."""
        h = self.m.LatencyHistogram(self.m.DEFAULT_BOUNDS)
        rng = random.Random(13)
        sample = lambda: 0.001 * 2 ** rng.uniform(0, 15)  # noqa: E731 - log-uniforme: toca todas las cubetas (también +Inf)
        for _ in range(5000):
            h.add(sample())
        before = deep_size(h)
        for _ in range(50_000):
            h.add(sample())
        after = deep_size(h)
        self.assertLessEqual(after, before + 64, f"el histograma ocupa {before} B con 5 000 valores y {after} B con 55 000: ¿guardas las latencias?")

    @unittest.skipIf(IS_PYODIDE, "tracemalloc no es fiable en el navegador: este test solo corre en local")
    def test_14_summarize_en_memoria_constante(self):
        """(Local) procesar 200 000 líneas generadas al vuelo no ocupa más de ~1 MB de pico."""
        import tracemalloc

        def gen(n):
            for i in range(n):
                yield access(200 if i % 50 else 503, 0.001 + (i % 997) / 400)
        tracemalloc.start()
        try:
            self.m.summarize(gen(200_000))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 1_000_000, f"pico de memoria {peak / 1e6:.1f} MB: no guardes líneas ni latencias")

    def test_99_rendimiento(self):
        """300 000 líneas mezcladas en una pasada lineal."""
        rng = random.Random(9930)
        pool = [access(rng.choice([200, 200, 503]), rng.uniform(0.001, 3.0)) for _ in range(500)]
        pool += [f"[1.0] NVRM: Xid (PCI:0000:5a:00): {x}, pid=1" for x in (79, 48, 94)] + ["ruido"] * 20

        def gen(n):
            for i in range(n):
                yield pool[(i * 7919) % len(pool)]
        with self.time_limit(4.0, "summarize de 300 000 líneas"):
            res = self.m.summarize(gen(300_000))
        self.expect(res["lines"], 300_000)
