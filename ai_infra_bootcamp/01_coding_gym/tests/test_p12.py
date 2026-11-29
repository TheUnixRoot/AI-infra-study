import heapq
import random
import time

from _gym import SLOWDOWN, GymTestCase


def brute_force(k, stream):
    """k-ésimo mayor (con duplicados) del flujo completo: ordena de mayor a menor y toma la posición k-1."""
    return sorted(stream, reverse=True)[k - 1]


def reference_stream(k, nums, vals):
    """Respuestas esperadas de `add` para listas grandes (min-heap acotado, escrito aparte de la solución)."""
    heap = heapq.nlargest(k, nums)
    heapq.heapify(heap)
    out = []
    for v in vals:
        if len(heap) < k:
            heapq.heappush(heap, v)
        elif v > heap[0]:
            heapq.heapreplace(heap, v)
        out.append(heap[0])
    return out


class TestKthLargest(GymTestCase):
    PROBLEM = "p12_kth_largest_stream"

    def run_stream(self, k, nums, vals):
        """Crea KthLargest, añade `vals` y compara cada respuesta con la fuerza bruta."""
        kl = self.m.KthLargest(k, list(nums))
        stream = list(nums)
        for v in vals:
            stream.append(v)
            got = kl.add(v)
            self.expect(got, brute_force(k, stream), k=k, nums=nums, añadidos_hasta_ahora=stream[len(nums):])

    def test_01_ejemplo_del_enunciado(self):
        """El ejemplo del enunciado (k = 3)."""
        kl = self.m.KthLargest(3, [4, 5, 8, 2])
        for val, expected in [(3, 4), (5, 5), (10, 5), (9, 8), (4, 8)]:
            self.expect(kl.add(val), expected, k=3, nums=[4, 5, 8, 2], val=val)

    def test_02_k_igual_a_uno_es_el_maximo(self):
        """Con k = 1 la respuesta es el máximo del flujo (desde un flujo vacío)."""
        kl = self.m.KthLargest(1, [])
        for val, expected in [(-3, -3), (-2, -2), (-4, -2), (7, 7), (7, 7), (0, 7)]:
            self.expect(kl.add(val), expected, k=1, val=val)

    def test_03_los_duplicados_cuentan(self):
        """Los duplicados cuentan: no es el k-ésimo valor distinto."""
        kl = self.m.KthLargest(2, [5, 5])
        self.expect(kl.add(5), 5, k=2, nums=[5, 5], val=5)
        self.expect(kl.add(1), 5, k=2, val=1)
        kl = self.m.KthLargest(3, [1, 1, 1])
        for val, expected in [(1, 1), (2, 1), (2, 1), (2, 2), (0, 2)]:
            self.expect(kl.add(val), expected, k=3, nums=[1, 1, 1], val=val)

    def test_04_flujo_inicial_con_k_menos_uno_elementos(self):
        """Flujo inicial con k-1 elementos: la primera llamada a add completa los k."""
        kl = self.m.KthLargest(3, [5, 1])
        for val, expected in [(3, 1), (10, 3), (2, 3), (7, 5)]:
            self.expect(kl.add(val), expected, k=3, nums=[5, 1], val=val)
        kl = self.m.KthLargest(4, [9, 8, 7])
        self.expect(kl.add(1), 1, k=4, nums=[9, 8, 7], val=1)
        self.expect(kl.add(8), 7, k=4, val=8)

    def test_05_k_igual_al_tamano_inicial(self):
        """k igual al tamaño del flujo inicial (el k-ésimo es el mínimo)."""
        kl = self.m.KthLargest(3, [1, 2, 3])
        for val, expected in [(0, 1), (5, 2), (1, 2), (4, 3)]:
            self.expect(kl.add(val), expected, k=3, nums=[1, 2, 3], val=val)

    def test_06_negativos_y_valores_extremos(self):
        """Negativos, cero y valores en los extremos del rango."""
        self.run_stream(2, [-10**9, 10**9, 0], [-5, 10**9, -10**9, 3, 0])
        self.run_stream(3, [-1, -2, -3, -4], [-1, -1, -10, 0])

    def test_07_no_muta_ni_conserva_la_lista_del_llamador(self):
        """No modifica `nums` ni depende de ella después del constructor."""
        nums = [4, 5, 8, 2]
        kl = self.m.KthLargest(3, nums)
        self.assertEqual(nums, [4, 5, 8, 2], "el constructor no debe modificar nums")
        nums.append(1000)
        nums[0] = -1000
        self.expect(kl.add(3), 4, k=3, nota="se cambió nums después de crear el objeto; no debe afectarle")

    def test_08_instancias_independientes(self):
        """Dos objetos KthLargest no comparten estado."""
        a = self.m.KthLargest(2, [1, 2])
        b = self.m.KthLargest(2, [100, 200])
        self.expect(a.add(3), 2, k=2, instancia="a")
        self.expect(b.add(50), 100, k=2, instancia="b")
        self.expect(a.add(0), 2, k=2, instancia="a")
        self.expect(b.add(300), 200, k=2, instancia="b")

    def test_09_contra_fuerza_bruta_aleatorio(self):
        """Cientos de flujos aleatorios (semilla fija) frente a ordenar el flujo completo."""
        rng = random.Random(77)
        for _ in range(300):
            k = rng.randint(1, 8)
            lo, hi = rng.choice([(0, 4), (-10, 10), (-10**9, 10**9)])
            nums = [rng.randint(lo, hi) for _ in range(rng.randint(max(0, k - 1), k + 6))]
            vals = [rng.randint(lo, hi) for _ in range(rng.randint(1, 25))]
            self.run_stream(k, nums, vals)

    def test_99_rendimiento(self):
        """k = 50 000, 100 000 iniciales y 200 000 inserciones: exige O(log k) por add."""
        rng = random.Random(99)
        k = 50_000
        nums = [rng.randint(-10**9, 10**9) for _ in range(100_000)]
        vals = [rng.randint(-10**9, 10**9) for _ in range(200_000)]
        expected = reference_stream(k, nums, vals)
        got = []
        budget = 1.2 * SLOWDOWN
        t0 = time.perf_counter()
        with self.time_limit(1.2, "construir e insertar 200 000 elementos con k = 50 000"):
            kl = self.m.KthLargest(k, nums)
            add = kl.add
            for i, v in enumerate(vals):
                got.append(add(v))
                if i % 250 == 249 and time.perf_counter() - t0 > budget:  # corta antes de que un O(n) tarde minutos
                    self.fail(f"Demasiado lento: abortado tras {i + 1} de {len(vals)} inserciones "
                              f"(límite {budget:.2f}s). Revisa la complejidad esperada del enunciado.")
        self.assertTrue(got == expected, "algún add devolvió un valor incorrecto en el test grande")
