import random

from _gym import GymTestCase


def brute_min_gpus(bookings):
    """Oráculo independiente: el máximo de reservas activas se alcanza en el inicio de alguna reserva (O(n²))."""
    best = 0
    for s, _ in bookings:
        best = max(best, sum(1 for a, b in bookings if a <= s < b))
    return best


class TestMinGpus(GymTestCase):
    PROBLEM = "p24_min_meeting_rooms"

    def check(self, bookings, expected):
        data = [list(b) for b in bookings]
        self.expect(self.m.min_gpus(data), expected, bookings=bookings)

    def test_01_ejemplos_del_enunciado(self):
        """Los cinco ejemplos del enunciado."""
        self.check([[0, 30], [5, 10], [15, 20]], 2)
        self.check([[7, 10], [2, 4]], 1)
        self.check([[1, 5], [5, 8], [8, 9]], 1)
        self.check([[1, 10], [2, 9], [3, 8], [4, 7]], 4)
        self.check([], 0)

    def test_02_una_reserva_y_disjuntas(self):
        """Una sola reserva o reservas que nunca coinciden: 1 GPU."""
        self.check([[3, 4]], 1)
        self.check([[1, 2], [3, 4], [5, 6]], 1)
        self.check([[5, 6], [1, 2], [3, 4]], 1)

    def test_03_intervalos_semiabiertos(self):
        """Terminar justo cuando otra empieza libera la GPU; solapar en 1 unidad no."""
        self.check([[1, 5], [5, 10]], 1)
        self.check([[5, 10], [1, 5]], 1)
        self.check([[1, 6], [5, 10]], 2)
        self.check([[1, 3], [3, 5], [1, 5]], 2)
        self.check([[1, 4], [4, 7], [7, 10], [2, 4], [4, 6]], 2)

    def test_04_todas_solapadas_y_duplicadas(self):
        """Reservas idénticas o con el mismo inicio necesitan una GPU cada una."""
        self.check([[1, 5], [1, 5], [1, 5]], 3)
        self.check([[0, 1], [0, 2], [0, 3]], 3)
        self.check([[0, 3], [1, 3], [2, 3]], 3)

    def test_05_no_basta_con_mirar_vecinos(self):
        """El pico no siempre lo forman reservas contiguas en la lista ordenada."""
        self.check([[1, 100], [2, 3], [4, 5], [6, 7], [2, 50]], 3)
        self.check([[0, 10], [1, 2], [3, 4], [5, 6], [7, 8], [9, 11]], 2)
        self.check([[1, 4], [2, 3], [3, 6], [5, 7]], 2)

    def test_06_negativos_y_valores_grandes(self):
        """Tiempos negativos y de hasta 10^9."""
        self.check([[-10, -5], [-6, 0], [-1, 3]], 2)
        self.check([[-10**9, 10**9], [0, 1], [10**9 - 1, 10**9]], 2)

    def test_07_no_modifica_la_entrada(self):
        """No muta `bookings` (ni su orden ni sus listas internas)."""
        data = [[15, 20], [0, 30], [5, 10]]
        snapshot = [list(b) for b in data]
        self.m.min_gpus(data)
        self.assertEqual(data, snapshot, "min_gpus no debe modificar bookings (¿has hecho bookings.sort()?)")

    def test_08_contra_oraculo_aleatorio(self):
        """Listas aleatorias pequeñas (semilla fija) comparadas con un oráculo de fuerza bruta."""
        rng = random.Random(2424)
        answers = set()
        for _ in range(400):
            n = rng.randint(0, 14)
            bookings = []
            for _ in range(n):
                s = rng.randint(-5, 25)
                bookings.append([s, s + rng.randint(1, 8)])
            expected = brute_min_gpus(bookings)
            answers.add(expected)
            self.check(bookings, expected)
        self.assertGreater(len(answers), 4)  # sanidad del propio test

    def test_99_rendimiento(self):
        """200 000 reservas desordenadas: exige O(n log n), no comparar todas con todas."""
        rng = random.Random(9924)
        # etapa 1: 4 000 reservas disjuntas barajadas (un algoritmo O(n²) tarda varios segundos)
        data = [[3 * i, 3 * i + 2] for i in range(4000)]
        rng.shuffle(data)
        with self.time_limit(0.3, "4 000 reservas disjuntas"):
            res = self.m.min_gpus(data)
        self.expect(res, 1, bookings="4000 disjuntas barajadas")
        # etapa 2: 50 000 franjas de 4 reservas que coinciden en [30, 50); la última termina justo cuando empieza la franja siguiente
        data = []
        for c in range(50_000):
            base = 100 * c
            data += [[base, base + 50], [base + 10, base + 60], [base + 20, base + 70], [base + 30, base + 100]]
        data.append([-10**9, -10**9 + 1])
        rng.shuffle(data)
        with self.time_limit(3.0, "200 001 reservas"):
            res = self.m.min_gpus(data)
        self.expect(res, 4, bookings="200001 reservas en 50000 franjas")
