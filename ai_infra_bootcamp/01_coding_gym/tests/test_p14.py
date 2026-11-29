import random
import time

from _gym import SLOWDOWN, GymTestCase


def expected_index(nums, target):
    """Referencia lineal (valores distintos): índice de target o -1."""
    return nums.index(target) if target in nums else -1


def rotations(base):
    """Todas las rotaciones a la izquierda de `base` (incluida la rotación 0)."""
    return [base[r:] + base[:r] for r in range(max(1, len(base)))]


class TestSearchRotated(GymTestCase):
    PROBLEM = "p14_search_rotated"

    def check(self, nums, target):
        res = self.m.search(list(nums), target)
        self.assertIsInstance(res, int, "debes devolver un índice entero (o -1)")
        self.expect(res, expected_index(nums, target), nums=nums, target=target)

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado."""
        self.expect(self.m.search([4, 5, 6, 7, 0, 1, 2], 0), 4, nums=[4, 5, 6, 7, 0, 1, 2], target=0)
        self.expect(self.m.search([4, 5, 6, 7, 0, 1, 2], 3), -1, nums=[4, 5, 6, 7, 0, 1, 2], target=3)
        self.expect(self.m.search([1, 2, 3, 4], 3), 2, nums=[1, 2, 3, 4], target=3)
        self.expect(self.m.search([3, 1], 1), 1, nums=[3, 1], target=1)
        self.expect(self.m.search([1], 0), -1, nums=[1], target=0)
        self.expect(self.m.search([], 5), -1, nums=[], target=5)

    def test_02_vacio_y_un_elemento(self):
        """Array vacío y array de un elemento."""
        self.check([], 0)
        self.check([], -1)
        self.check([9], 9)
        self.check([9], 8)
        self.check([9], 10)

    def test_03_dos_y_tres_elementos(self):
        """Arrays de 2 y 3 elementos en todas sus rotaciones."""
        for base in ([1, 2], [1, 2, 3], [-5, 0, 5]):
            for nums in rotations(base):
                for t in range(min(base) - 2, max(base) + 3):
                    self.check(nums, t)

    def test_04_sin_rotar(self):
        """Array ya ordenado (rotación 0): cada elemento y valores ausentes."""
        nums = [-7, -3, 0, 2, 5, 11, 20]
        for t in nums + [-8, -4, 1, 3, 12, 21]:
            self.check(nums, t)

    def test_05_todas_las_rotaciones_exhaustivo(self):
        """Todas las rotaciones de arrays de hasta 12 elementos, con todos los objetivos presentes y ausentes."""
        for n in range(0, 13):
            for step, start in ((2, 0), (3, -20), (1, 5)):
                base = [start + step * i for i in range(n)]
                lo, hi = start - step, start + step * n + 1
                for nums in rotations(base):
                    for t in range(lo, hi + 1):
                        self.check(nums, t)

    def test_06_primero_ultimo_y_pivote(self):
        """Objetivo en el primer elemento, en el último, en el pivote y fuera del rango."""
        nums = [40, 50, 60, 70, 80, 10, 20, 30]
        self.expect(self.m.search(list(nums), 40), 0, nums=nums, target=40)
        self.expect(self.m.search(list(nums), 30), 7, nums=nums, target=30)
        self.expect(self.m.search(list(nums), 10), 5, nums=nums, target=10)
        self.expect(self.m.search(list(nums), 80), 4, nums=nums, target=80)
        self.expect(self.m.search(list(nums), 5), -1, nums=nums, target=5)
        self.expect(self.m.search(list(nums), 90), -1, nums=nums, target=90)
        self.expect(self.m.search(list(nums), 35), -1, nums=nums, target=35)

    def test_07_negativos_y_valores_extremos(self):
        """Negativos y valores en los extremos del rango."""
        nums = [0, 5, 10**9, -10**9, -3, -1]
        for t in nums + [-10**9 + 1, 10**9 - 1, 3, -2]:
            self.check(nums, t)

    def test_08_no_modifica_la_entrada(self):
        """No debe mutar el array de entrada."""
        nums = [4, 5, 6, 7, 0, 1, 2]
        self.m.search(nums, 0)
        self.m.search(nums, 3)
        self.assertEqual(nums, [4, 5, 6, 7, 0, 1, 2], "search no debe modificar nums")

    def test_09_contra_fuerza_bruta_aleatorio(self):
        """Cientos de arrays aleatorios (semilla fija) rotados al azar frente a una búsqueda lineal."""
        rng = random.Random(4242)
        for _ in range(300):
            n = rng.randint(1, 80)
            base = sorted(rng.sample(range(-500, 500), n))
            r = rng.randrange(n)
            nums = base[r:] + base[:r]
            targets = nums + [rng.randint(-520, 520) for _ in range(10)]
            for t in targets:
                self.check(nums, t)

    def test_99_rendimiento(self):
        """2 000 000 de elementos y 1 000 búsquedas: exige O(log n) (una búsqueda lineal tarda segundos)."""
        n, rot = 2_000_000, 1_234_567
        base = list(range(0, 2 * n, 2))  # valores pares: los impares están ausentes
        nums = base[rot:] + base[:rot]
        del base
        rng = random.Random(8)
        targets, expected = [], []
        for i in range(1_000):
            b = rng.randrange(n)
            if i % 3 == 0:  # ausente (impar o fuera del rango)
                targets.append(2 * b + 1 if i % 6 else -1)
                expected.append(-1)
            else:  # presente: el valor 2*b está en el índice (b - rot) mod n
                targets.append(2 * b)
                expected.append((b - rot) % n)
        targets[0], expected[0] = 2 * n + 1, -1
        targets[1], expected[1] = nums[0], 0
        targets[2], expected[2] = nums[-1], n - 1
        got = []
        budget = 0.5 * SLOWDOWN
        t0 = time.perf_counter()
        with self.time_limit(0.5, "1 000 búsquedas en un array de 2 000 000"):
            search = self.m.search
            for i, t in enumerate(targets):
                got.append(search(nums, t))
                if time.perf_counter() - t0 > budget:  # corta antes de que una búsqueda lineal tarde segundos
                    self.fail(f"Demasiado lento: abortado tras {i + 1} de {len(targets)} búsquedas "
                              f"(límite {budget:.2f}s). Revisa la complejidad esperada del enunciado.")
        self.assertTrue(got == expected, "alguna búsqueda devolvió un índice incorrecto en el array grande")
