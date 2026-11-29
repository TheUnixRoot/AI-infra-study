import random

from _gym import GymTestCase


def brute(nums):
    """Referencia obvia (O(n log n)): ordena los distintos y mide la racha más larga."""
    vals = sorted(set(nums))
    best = run = 0
    for i, v in enumerate(vals):
        run = run + 1 if i and v == vals[i - 1] + 1 else 1
        best = max(best, run)
    return best


class TestLongestConsecutive(GymTestCase):
    PROBLEM = "p05_longest_consecutive"
    _lento = False  # lo activa test_97 si falla por tiempo, para no colgar test_99 con una solución O(n²)

    def check(self, nums, esperado):
        res = self.m.longest_consecutive(list(nums))
        self.expect(res, esperado, nums=nums)

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado."""
        self.check([100, 4, 200, 1, 3, 2], 4)
        self.check([0, 3, 7, 2, 5, 8, 4, 6, 0, 1], 9)
        self.check([1, 0, 1, 2], 3)
        self.check([], 0)

    def test_02_vacio_y_un_elemento(self):
        """Lista vacía y listas de un solo elemento."""
        self.check([], 0)
        self.check([5], 1)
        self.check([-7], 1)
        self.check([0], 1)

    def test_03_duplicados(self):
        """Los duplicados cuentan una sola vez y no rompen la secuencia."""
        self.check([1, 1, 1], 1)
        self.check([1, 2, 2, 3, 3, 3], 3)
        self.check([0, 0, -1, -1], 2)
        self.check([5, 5, 7, 7, 6], 3)

    def test_04_negativos_y_cero(self):
        """Secuencias con negativos que cruzan el cero."""
        self.check([-3, -2, -1, 0, 1], 5)
        self.check([-1, 1, 0], 3)
        self.check([-5, -3, -1], 1)
        self.check([-10, -9, -8, 8, 9], 3)

    def test_05_desordenado_y_con_empates(self):
        """Valores desordenados; varias secuencias de la misma longitud."""
        self.check([9, 1, 4, 7, 3, -1, 0, 5, 8, -1, 6], 7)
        self.check([1, 2, 3, 10, 11, 12], 3)
        self.check([30, 10, 20], 1)

    def test_06_valores_extremos(self):
        """Valores en los extremos ±10^9 (sin depender del rango de valores)."""
        self.check([10**9, 10**9 - 1, -(10**9)], 2)
        self.check([-(10**9), -(10**9) + 1, -(10**9) + 2], 3)
        self.check([-(10**9), 10**9], 1)

    def test_07_no_modifica_la_entrada(self):
        """No debe mutar la lista de entrada."""
        data = [100, 4, 200, 1, 3, 2]
        self.m.longest_consecutive(data)
        self.assertEqual(data, [100, 4, 200, 1, 3, 2], "longest_consecutive no debe modificar nums")

    def test_08_contra_fuerza_bruta(self):
        """400 entradas pseudoaleatorias (semilla fija) contra ordenar y recorrer."""
        rng = random.Random(555)
        for _ in range(400):
            nums = [rng.randint(-12, 12) for _ in range(rng.randint(0, 25))]
            self.check(nums, brute(nums))

    def test_97_rendimiento_cuadratico(self):
        """n = 6 000 formando una única secuencia: contar desde cada elemento es O(n²)."""
        n = 6_000
        nums = list(range(-n // 2, n - n // 2))
        random.Random(97).shuffle(nums)
        try:
            with self.time_limit(0.1, "longest_consecutive con 6 000 elementos consecutivos"):
                res = self.m.longest_consecutive(nums)
        except AssertionError:
            type(self)._lento = True
            raise
        self.expect(res, n, n=n)

    def test_99_rendimiento(self):
        """~160 000 elementos con miles de secuencias, huecos y duplicados: exige O(n) (u O(n log n) ordenando)."""
        if type(self)._lento:
            self.fail("No se ejecuta con ~160 000 elementos: tu solución ya falló el test de n = 6 000 por tiempo.")
        rng = random.Random(99)
        mayor = 7_777
        longitudes = [mayor] + [rng.randint(1, 60) for _ in range(4_500)]
        rng.shuffle(longitudes)
        nums = []
        inicio = -(10**9)
        for largo in longitudes:
            nums.extend(range(inicio, inicio + largo))
            inicio += largo + 1 + rng.randint(0, 3)  # al menos un valor sin usar entre secuencias
        nums += [rng.choice(nums) for _ in range(15_000)]  # duplicados
        rng.shuffle(nums)
        with self.time_limit(1.0, f"longest_consecutive con {len(nums)} elementos"):
            res = self.m.longest_consecutive(nums)
        self.expect(res, mayor, n=len(nums))
