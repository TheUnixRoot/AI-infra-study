import time
from itertools import islice

from _gym import SLOWDOWN, GymTestCase


class Counted:
    """Iterable que cuenta cuántas veces se le pide `iter()` y cuántos registros se han leído de él."""

    def __init__(self, items):
        self.items = list(items)
        self.iters = 0
        self.pulled = 0

    def __iter__(self):
        self.iters += 1
        return self._gen()

    def _gen(self):
        for x in self.items:
            self.pulled += 1
            yield x


def ticks(start, step, name):
    """Stream infinito de (t, '<name>@<t>')."""
    t = start
    while True:
        yield (t, f"{name}@{t}")
        t += step


class TestMergeLogs(GymTestCase):
    PROBLEM = "p33_merge_k_log_streams"

    def merged(self, *streams, **kw):
        return list(self.m.merge_logs(*streams, **kw))

    def test_01_ejemplos_del_enunciado(self):
        """Los tres ejemplos del enunciado (empate, streams infinitos y check_sorted)."""
        a = [(1, "a1"), (4, "a2"), (9, "a3")]
        b = [(2, "b1"), (4, "b2")]
        self.expect(self.merged(a, b, []), [(1, "a1"), (2, "b1"), (4, "a2"), (4, "b2"), (9, "a3")], a=a, b=b)
        got = list(islice(self.m.merge_logs(ticks(0, 3, "x"), ticks(1, 2, "y")), 5))
        self.expect(got, [(0, "x@0"), (1, "y@1"), (3, "x@3"), (3, "y@3"), (5, "y@5")])
        with self.assertRaises(self.m.UnsortedStreamError) as cm:
            self.merged([(1, "a"), (5, "b"), (3, "c")], check_sorted=True)
        self.assertEqual(cm.exception.stream_index, 0)

    def test_02_mezcla_basica_de_varios_streams(self):
        """Mezcla de 3 streams con distintos tamaños y huecos."""
        s0 = [(1, "a"), (10, "b"), (11, "c")]
        s1 = [(2, "d"), (3, "e"), (4, "f"), (5, "g")]
        s2 = [(0, "h"), (20, "i")]
        esperado = sorted(s0 + s1 + s2)
        self.expect(self.merged(s0, s1, s2), esperado)
        self.expect(self.merged(s2, s0, s1), esperado, orden="streams permutados (sin empates el resultado es el mismo)")

    def test_03_empates_por_indice_de_stream(self):
        """Con la misma clave gana el stream de menor índice; dentro de un stream se conserva el orden."""
        s0 = [(5, "s0-a"), (5, "s0-b"), (7, "s0-c")]
        s1 = [(5, "s1-a"), (7, "s1-b"), (7, "s1-c")]
        s2 = [(5, "s2-a"), (6, "s2-b")]
        self.expect(
            self.merged(s0, s1, s2),
            [(5, "s0-a"), (5, "s0-b"), (5, "s1-a"), (5, "s2-a"), (6, "s2-b"), (7, "s0-c"), (7, "s1-b"), (7, "s1-c")],
        )
        self.expect(
            self.merged(s2, s1, s0)[:4],
            [(5, "s2-a"), (5, "s1-a"), (5, "s0-a"), (5, "s0-b")],
            nota="con los streams en otro orden cambia el desempate",
        )

    def test_04_streams_vacios_k0_y_k1(self):
        """Sin streams, todos vacíos, un solo stream y mezclas con vacíos."""
        self.expect(self.merged(), [])
        self.expect(self.merged([], [], []), [])
        self.expect(self.merged([(1, "a"), (2, "b")]), [(1, "a"), (2, "b")], k=1)
        self.expect(self.merged([], [(1, "a")], [], [(0, "z"), (2, "b")], []), [(0, "z"), (1, "a"), (2, "b")])
        self.expect(self.merged(iter([]), (x for x in [])), [])

    def test_05_acepta_cualquier_iterable_y_no_modifica_listas(self):
        """Listas, tuplas, generadores, iteradores y map(): se consumen sin modificar las listas originales."""
        lst = [(1, "l1"), (6, "l2")]
        tup = ((2, "t1"), (7, "t2"))
        gen = ((i, f"g{i}") for i in (3, 8))
        itr = iter([(4, "i1"), (9, "i2")])
        mp = map(lambda i: (i, f"m{i}"), (5, 10))
        snapshot = list(lst)
        got = self.merged(lst, tup, gen, itr, mp)
        self.expect([t for t, _ in got], list(range(1, 11)))
        self.expect(lst, snapshot, nota="la lista de entrada no debe modificarse")

    def test_06_devuelve_un_iterador_con_los_mismos_objetos(self):
        """El resultado es un iterador que agota con StopIteration y entrega los registros originales."""
        r1, r2, r3 = (1, "x"), (2, "y"), (2, "z")
        it = self.m.merge_logs([r1, r2], [r3])  # r2 y r3 empatan: gana el stream 0
        self.assertIs(iter(it), it, "debe ser un iterador (iter(it) is it), no una lista")
        out = [next(it), next(it), next(it)]
        self.assertIs(out[0], r1)
        self.assertIs(out[1], r2)
        self.assertIs(out[2], r3)
        for _ in range(2):
            with self.assertRaises(StopIteration):
                next(it)

    def test_07_no_lee_nada_hasta_que_se_le_pide(self):
        """Llamar a merge_logs no toca los streams; producir n registros lee como mucho n + K."""
        streams = [Counted([(i + 5 * j, f"s{i}") for j in range(50)]) for i in range(5)]
        it = self.m.merge_logs(*streams)
        self.expect([(s.iters, s.pulled) for s in streams], [(0, 0)] * 5, nota="aún no se ha pedido ningún registro")
        taken = list(islice(it, 20))
        self.expect(len(taken), 20)
        pulled = sum(s.pulled for s in streams)
        self.assertLessEqual(pulled, 20 + 5, f"se leyeron {pulled} registros para emitir 20 con K=5: máximo 25 (adelanto 1 por stream)")
        self.assertGreaterEqual(pulled, 20)
        self.assertTrue(all(s.iters == 1 for s in streams), "cada stream debe recorrerse con un único iter()")

    def test_08_streams_infinitos_con_islice(self):
        """Con streams infinitos devuelve los primeros elementos ordenados sin colgarse."""
        got = list(islice(self.m.merge_logs(ticks(0, 7, "a"), ticks(3, 5, "b"), ticks(1, 11, "c")), 300))
        todos = [t for t in range(0, 7 * 300, 7)] + [t for t in range(3, 3 + 5 * 300, 5)] + [t for t in range(1, 1 + 11 * 300, 11)]
        # los timestamps pueden empatar entre streams: se compara la secuencia de timestamps, que sí es única
        self.expect([t for t, _ in got], sorted(todos)[:300], nota="los 300 primeros timestamps de la mezcla")
        self.expect(len(set(got)), 300, nota="no puede repetir ni perder registros")
        for t, line in got:
            self.assertTrue(line.endswith(f"@{t}"), f"registro corrupto: {(t, line)}")

    def test_09_key_personalizada_y_registros_no_comparables(self):
        """`key` define la clave; los registros (dicts, objetos) no se comparan nunca."""
        a = [{"ts": 1, "msg": "a1"}, {"ts": 3, "msg": "a2"}, {"ts": 3, "msg": "a3"}]
        b = [{"ts": 2, "msg": "b1"}, {"ts": 3, "msg": "b2"}]
        out = self.merged(a, b, key=lambda r: r["ts"])
        self.expect([r["msg"] for r in out], ["a1", "b1", "a2", "a3", "b2"], nota="empate en ts=3: stream 0 primero y orden interno")
        # streams descendentes: la clave es -timestamp
        d0 = [(9, "x"), (5, "y"), (1, "z")]
        d1 = [(8, "u"), (5, "v")]
        self.expect(self.merged(d0, d1, key=lambda r: -r[0]), [(9, "x"), (8, "u"), (5, "y"), (5, "v"), (1, "z")])
        # las líneas son objetos no comparables y hay empates entre streams
        o1, o2, o3 = object(), object(), object()
        self.expect(self.merged([(1, o1), (2, o2)], [(1, o3)]), [(1, o1), (1, o3), (2, o2)])

    def test_10_check_sorted_detecta_el_stream_desordenado(self):
        """check_sorted=True lanza UnsortedStreamError con el índice del stream mal ordenado, al leerlo."""
        good0 = [(1, "a"), (2, "b"), (9, "c")]
        bad1 = [(1, "x"), (3, "y"), (3, "z"), (2, "w")]  # 2 < 3: desordenado
        good2 = [(4, "p"), (5, "q")]
        with self.assertRaises(self.m.UnsortedStreamError) as cm:
            self.merged(good0, bad1, good2, check_sorted=True)
        self.assertIsInstance(cm.exception, ValueError)
        self.assertEqual(cm.exception.stream_index, 1, "debe indicar el índice del stream desordenado")
        it = self.m.merge_logs([(1, "a"), (5, "b"), (3, "c")], [(2, "d"), (4, "e")], check_sorted=True)
        self.expect([next(it), next(it), next(it)], [(1, "a"), (2, "d"), (4, "e")], nota="el error no debe saltar antes de leer el registro malo")
        with self.assertRaises(self.m.UnsortedStreamError):
            list(it)
        with self.assertRaises(self.m.UnsortedStreamError) as cm:
            self.merged([(1, "a"), (2, "b")], key=lambda r: -r[0], check_sorted=True)  # claves -1, -2: decrecen
        self.assertEqual(cm.exception.stream_index, 0)

    def test_11_check_sorted_acepta_claves_iguales_y_por_defecto_no_comprueba(self):
        """Claves repetidas son válidas con check_sorted; sin la opción no se lanza nada."""
        s = [(1, "a"), (1, "b"), (2, "c"), (2, "d")]
        self.expect(self.merged(s, [(1, "z"), (2, "y")], check_sorted=True), [(1, "a"), (1, "b"), (1, "z"), (2, "c"), (2, "d"), (2, "y")])
        out = self.merged([(1, "a"), (5, "b"), (3, "c")])  # desordenado pero sin check_sorted: no lanza
        self.expect(len(out), 3)

    def test_12_las_excepciones_del_stream_se_propagan(self):
        """Si un stream lanza al leerlo, la excepción llega al consumidor."""

        class DiskError(OSError):
            pass

        def broken():
            yield (1, "ok")
            raise DiskError("disco roto")

        with self.assertRaises(DiskError):
            list(self.m.merge_logs(broken(), [(2, "b")]))

    def test_99_rendimiento(self):
        """1 000 000 de registros de 200 streams con empates: O(N log K) en tiempo y O(K) en memoria."""
        k, per = 200, 5_000

        def stream(i):
            return ((j, i) for j in range(per))  # en cada instante j empatan los 200 streams

        budget = 12.0 * SLOWDOWN
        t0 = time.perf_counter()
        it = self.m.merge_logs(*(stream(i) for i in range(k)))
        n = 0
        for j, i in it:
            if (j, i) != divmod(n, k):
                self.fail(f"el registro {n} debería ser (t={n // k}, stream={n % k}) y fue ({j}, {i})")
            n += 1
            if n % 20_000 == 0 and time.perf_counter() - t0 > budget:
                self.fail(
                    f"Demasiado lento: {n} de {k * per} registros en {time.perf_counter() - t0:.1f}s "
                    f"(límite {budget:.0f}s). ¿Recorres los K frentes en cada paso?"
                )
        self.expect(n, k * per, nota="registros emitidos")
        elapsed = time.perf_counter() - t0
        if elapsed > budget:
            self.fail(f"Demasiado lento: 1 000 000 de registros en {elapsed:.1f}s (límite {budget:.0f}s)")
