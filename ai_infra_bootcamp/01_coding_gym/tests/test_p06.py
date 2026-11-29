import random
from collections import Counter
from itertools import combinations

from _gym import GymTestCase


def norm(res):
    """Forma normal: cada tripleta ordenada y la lista ordenada (conserva repetidos para detectarlos)."""
    return sorted(tuple(sorted(t)) for t in res)


def brute(nums):
    """Referencia cúbica y obviamente correcta: todas las combinaciones de 3 posiciones, deduplicadas por valores."""
    return sorted({tuple(sorted(c)) for c in combinations(nums, 3) if sum(c) == 0})


def oracle(nums):
    """Referencia rápida O(d²) sobre los d valores distintos (a <= b <= c) con control de multiplicidades."""
    counts = Counter(nums)
    vals = sorted(counts)
    out = []
    for i, a in enumerate(vals):
        if a > 0:
            break
        for b in vals[i:]:
            c = -a - b
            if c < b:
                break
            if c not in counts:
                continue
            if a == b == c:
                ok = counts[a] >= 3
            elif a == b:
                ok = counts[a] >= 2
            elif b == c:
                ok = counts[b] >= 2
            else:
                ok = True
            if ok:
                out.append((a, b, c))
    return out


class TestThreeSum(GymTestCase):
    PROBLEM = "p06_three_sum"
    _lento = False  # lo activa test_97 si falla por tiempo, para no colgar los tests grandes con una solución O(n³)

    def run_case(self, nums):
        """Ejecuta la solución con una copia y comprueba el formato de la salida."""
        res = self.m.three_sum(list(nums))
        self.assertIsInstance(res, list, "debes devolver una lista de tripletas")
        for t in res:
            self.assertEqual(len(t), 3, f"cada tripleta debe tener 3 valores y tienes {t!r}")
        return res

    def check(self, nums, esperado=None):
        res = self.run_case(nums)
        self.expect(norm(res), brute(nums) if esperado is None else esperado, nums=nums)

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado (sin importar el orden de tripletas ni de valores)."""
        self.check([-1, 0, 1, 2, -1, -4], [(-1, -1, 2), (-1, 0, 1)])
        self.check([0, 1, 1], [])
        self.check([0, 0, 0], [(0, 0, 0)])
        self.check([0, 0, 0, 0], [(0, 0, 0)])

    def test_02_menos_de_tres_elementos(self):
        """Lista vacía, un elemento o dos elementos: no hay tripletas."""
        self.check([], [])
        self.check([0], [])
        self.check([1, -1], [])

    def test_03_sin_solucion(self):
        """Casos sin ninguna tripleta (todos positivos, todos negativos, sumas que no cuadran)."""
        self.check([1, 2, 3, 4], [])
        self.check([-5, -4, -3, -2, -1], [])
        self.check([-1, 1, 5, 7], [])

    def test_04_duplicados_no_repiten_tripletas(self):
        """Valores repetidos no deben producir tripletas repetidas, pero sí las que usan un valor dos veces."""
        self.check([-1, -1, -1, 0, 0, 1, 1, 2, 2], [(-1, -1, 2), (-1, 0, 1)])
        self.check([-2, 0, 0, 2, 2], [(-2, 0, 2)])
        self.check([-2, 0, 1, 1, 2], [(-2, 0, 2), (-2, 1, 1)])
        self.check([3, 0, -2, -1, 1, 2])

    def test_05_ceros(self):
        """Ceros: con 3 o más aparece [0, 0, 0] una sola vez; con 1 o 2 solo valen combinadas con ±x."""
        self.check([0, 0, 0, 0, 0], [(0, 0, 0)])
        self.check([0, 0, 1, -1], [(-1, 0, 1)])
        self.check([0, 0, 5], [])

    def test_06_negativos_y_extremos(self):
        """Valores grandes en magnitud (±10^5) y mezcla de negativos."""
        self.check([-100000, 0, 100000], [(-100000, 0, 100000)])
        self.check([-100000, -100000, 100000, 100000, 0])
        self.check([-4, -2, -2, -2, 0, 1, 2, 2, 2, 3, 3, 4, 4, 6, 6])

    def test_07_no_devuelve_tripletas_con_el_mismo_indice_repetido(self):
        """No puede reutilizar un mismo elemento: [-2, 1] no forma [-2, 1, 1] con un solo 1."""
        self.check([-2, 1], [])
        self.check([-2, 1, 3], [])
        self.check([-4, 2, 5], [])

    def test_08_contra_fuerza_bruta(self):
        """400 entradas pseudoaleatorias (semilla fija, muchos duplicados) contra la versión cúbica."""
        rng = random.Random(606)
        for _ in range(400):
            nums = [rng.randint(-6, 6) for _ in range(rng.randint(0, 14))]
            self.check(nums)

    def test_97_rendimiento_cubico(self):
        """n = 500 valores aleatorios: probar todas las tripletas (O(n³)) no termina a tiempo."""
        rng = random.Random(97)
        nums = [rng.randint(-100_000, 100_000) for _ in range(500)]
        try:
            with self.time_limit(0.3, "three_sum con 500 valores aleatorios"):
                res = self.run_case(nums)
        except AssertionError:
            type(self)._lento = True
            raise
        self.expect(norm(res), oracle(nums), nums=nums)

    def test_98_muchos_duplicados(self):
        """3000 elementos con muy pocos valores distintos: hay que saltar los duplicados."""
        if type(self)._lento:
            self.fail("No se ejecuta con n = 3000: tu solución ya falló el test de n = 500 por tiempo.")
        rng = random.Random(98)
        casos = [
            ("3000 valores entre -3 y 3", [rng.randint(-3, 3) for _ in range(3_000)]),
            ("1000 de -1, 1000 de 0 y 1000 de 1", [-1] * 1_000 + [0] * 1_000 + [1] * 1_000),
            ("-2, 1, 0 y 2 repetidos cientos de veces", [-2] * 1_000 + [1] * 1_000 + [0] * 500 + [2] * 500),
        ]
        for nombre, nums in casos:
            rng.shuffle(nums)
            with self.time_limit(0.3, f"three_sum con {nombre}"):
                res = self.run_case(nums)
            self.expect(norm(res), oracle(nums), caso=nombre)

    def test_99_rendimiento(self):
        """n = 3000: todo ceros y una entrada grande de valores acotados: exige O(n²) saltando duplicados."""
        if type(self)._lento:
            self.fail("No se ejecuta con n = 3000: tu solución ya falló el test de n = 500 por tiempo.")
        rng = random.Random(99)
        casos = [
            ("3000 ceros", [0] * 3_000, [(0, 0, 0)], 0.3),
            ("1200 valores aleatorios en [-1000, 1000]", [rng.randint(-1_000, 1_000) for _ in range(1_200)], None, 1.0),
        ]
        for nombre, nums, esperado, limite in casos:
            with self.time_limit(limite, f"three_sum con {nombre}"):
                res = self.run_case(nums)
            self.expect(norm(res), oracle(nums) if esperado is None else esperado, caso=nombre)
