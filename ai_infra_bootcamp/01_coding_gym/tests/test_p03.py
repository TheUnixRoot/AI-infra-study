import random
from collections import Counter

from _gym import GymTestCase


def brute_top_k(nums, k):
    """Referencia obvia: ordena todas las frecuencias y toma las k primeras."""
    ranked = sorted(Counter(nums).items(), key=lambda kv: -kv[1])
    return {v for v, _ in ranked[:k]}


def valid_ks(nums):
    """Valores de k sin empate en el corte (los que el enunciado permite)."""
    freqs = sorted(Counter(nums).values(), reverse=True)
    d = len(freqs)
    return [k for k in range(1, d + 1) if k == d or freqs[k - 1] != freqs[k]]


class TestTopKFrequent(GymTestCase):
    PROBLEM = "p03_top_k_frequent"

    def check(self, nums, k, expected=None):
        data = list(nums)
        res = self.m.top_k_frequent(data, k)
        if expected is None:
            expected = brute_top_k(nums, k)
        self.assertIsInstance(res, list, "debes devolver una lista con los k valores")
        self.assertEqual(len(res), k, f"debes devolver exactamente k={k} valores y devolviste {len(res)}: {res}")
        self.assertEqual(len(set(res)), k, f"hay valores repetidos en tu resultado: {res}")
        self.expect(set(res), set(expected), nums=nums, k=k)

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado (el orden de salida es libre)."""
        self.check([1, 1, 1, 2, 2, 3], 2, {1, 2})
        self.check([1], 1, {1})
        self.check([4, 4, 4, 4, 5, 5, 5, 6, 6, 7], 3, {4, 5, 6})
        self.check([-1, -1, 0, 0, 0, 9], 1, {0})

    def test_02_devuelve_valores_no_frecuencias(self):
        """Debe devolver los valores del array, no cuántas veces aparecen."""
        self.check([7, 7, 7, 7, 8, 8, 9], 2, {7, 8})
        self.check([2, 2, 2, 2, 2, 3, 3, 3, 3, 4], 1, {2})

    def test_03_negativos_cero_y_valores_extremos(self):
        """Negativos, cero y valores de ±10^9."""
        self.check([-5, -5, -5, 0, 0, 3], 2, {-5, 0})
        self.check([10**9, 10**9, -10**9, -10**9, -10**9, 0], 2, {10**9, -10**9})
        self.check([0, 0, 0, 0], 1, {0})

    def test_04_k_igual_al_numero_de_distintos(self):
        """Si k es el número de valores distintos, se devuelven todos (aunque haya empates entre ellos)."""
        self.check([3, 1, 2, 3, 1, 3], 3, {1, 2, 3})
        self.check([5, 6, 7], 3, {5, 6, 7})
        self.check([8, 8, 8], 1, {8})

    def test_05_empates_dentro_del_top(self):
        """Empates entre los elegidos (permitidos) siempre que no haya empate en el corte."""
        self.check([1, 1, 2, 2, 3, 3, 4], 3, {1, 2, 3})
        self.check([9, 9, 8, 8, 7, 6], 2, {9, 8})

    def test_06_no_modifica_la_entrada(self):
        """No debe mutar la lista de entrada."""
        data = [1, 1, 1, 2, 2, 3]
        self.m.top_k_frequent(data, 2)
        self.assertEqual(data, [1, 1, 1, 2, 2, 3], "top_k_frequent no debe modificar nums")

    def test_07_contra_fuerza_bruta(self):
        """300 entradas pseudoaleatorias (semilla fija) contra ordenar todas las frecuencias."""
        rng = random.Random(31337)
        for _ in range(300):
            n = rng.randint(1, 30)
            nums = [rng.randint(-5, 5) for _ in range(n)]
            self.check(nums, rng.choice(valid_ks(nums)))

    def test_99_rendimiento(self):
        """~36 000 elementos con ~4 000 valores distintos: exige contar en una pasada, no re-contar por valor."""
        rng = random.Random(3)
        nums = []
        top = [-5000 + i for i in range(10)]  # frecuencias 2000, 1900, ..., 1100: el resto aparece <= 9 veces
        for i, v in enumerate(top):
            nums += [v] * (2000 - 100 * i)
        for j in range(4_000):
            nums += [10**6 + j] * rng.randint(1, 9)
        rng.shuffle(nums)
        with self.time_limit(0.3, f"top_k_frequent con {len(nums)} elementos (k=10 y k=3)"):
            res10 = self.m.top_k_frequent(nums, 10)
            res3 = self.m.top_k_frequent(nums, 3)
        self.assertEqual(set(res10), set(top), "los 10 más frecuentes no coinciden")
        self.assertEqual(len(res10), 10)
        self.assertEqual(set(res3), set(top[:3]), "los 3 más frecuentes no coinciden")
        self.assertEqual(len(res3), 3)
