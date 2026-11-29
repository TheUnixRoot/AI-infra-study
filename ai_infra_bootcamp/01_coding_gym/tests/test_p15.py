import random

from _gym import GymTestCase


def hours_needed(piles, speed):
    return sum(-(-p // speed) for p in piles)  # techo con enteros


def brute_force(piles, h):
    """Referencia lineal: la primera velocidad k = 1, 2, 3... con la que llega a tiempo (solo para montones pequeños)."""
    k = 1
    while hours_needed(piles, k) > h:
        k += 1
    return k


def binary_search_reference(piles, h):
    """Búsqueda binaria estándar, escrita aparte de la solución, para los casos grandes del test de rendimiento."""
    lo, hi = 1, max(piles)
    while lo < hi:
        mid = (lo + hi) // 2
        if hours_needed(piles, mid) <= h:
            hi = mid
        else:
            lo = mid + 1
    return lo


class TestMinEatingSpeed(GymTestCase):
    PROBLEM = "p15_min_eating_speed"

    def check(self, piles, h):
        """Comprueba contra la fuerza bruta (solo montones pequeños) y que no se muta la entrada."""
        data = list(piles)
        res = self.m.min_eating_speed(data, h)
        self.assertIsInstance(res, int, "debes devolver un entero")
        self.assertEqual(data, list(piles), "min_eating_speed no debe modificar piles")
        self.expect(res, brute_force(piles, h), piles=piles, h=h)

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado."""
        for piles, h, expected in [([3, 6, 7, 11], 8, 4), ([30, 11, 23, 4, 20], 5, 30), ([30, 11, 23, 4, 20], 6, 23),
                                   ([10], 3, 4), ([5, 5, 5], 100, 1)]:
            self.expect(self.m.min_eating_speed(list(piles), h), expected, piles=piles, h=h)

    def test_02_h_igual_al_numero_de_montones(self):
        """Con h = len(piles) cada montón debe acabarse en una hora: k = max(piles)."""
        for piles in ([7], [1, 1, 1], [3, 9, 4], [30, 11, 23, 4, 20], [100, 1, 1, 50]):
            self.expect(self.m.min_eating_speed(list(piles), len(piles)), max(piles), piles=piles, h=len(piles))

    def test_03_h_muy_grande_da_velocidad_uno(self):
        """Con horas de sobra (h >= suma de todos los montones) basta k = 1."""
        for piles in ([1], [3, 6, 7, 11], [2, 2, 2, 2]):
            for h in (sum(piles), sum(piles) + 1, 10**9):
                self.expect(self.m.min_eating_speed(list(piles), h), 1, piles=piles, h=h)

    def test_04_un_solo_monton(self):
        """Un único montón: el mínimo k tal que ceil(p / k) <= h."""
        self.check([1], 1)
        self.check([100], 1)
        self.check([100], 7)
        self.check([100], 100)
        self.check([10], 3)
        self.check([97], 10)

    def test_05_divisiones_exactas_y_con_resto(self):
        """Montones múltiplos exactos de k y montones con resto (cuidado con el techo)."""
        self.check([4, 4, 4], 6)
        self.check([4, 4, 4], 5)
        self.check([5, 5], 3)
        self.check([6, 9, 12], 7)
        self.check([9, 9, 9, 9], 8)
        self.check([1, 1, 1, 1000], 5)

    def test_06_no_modifica_la_entrada(self):
        """No debe mutar la lista de montones (p. ej. al ordenarla)."""
        piles = [30, 11, 23, 4, 20]
        self.m.min_eating_speed(piles, 6)
        self.assertEqual(piles, [30, 11, 23, 4, 20], "min_eating_speed no debe modificar piles")

    def test_07_contra_fuerza_bruta_aleatorio(self):
        """Cientos de casos aleatorios (semilla fija) frente a probar k = 1, 2, 3..."""
        rng = random.Random(2718)
        for _ in range(400):
            n = rng.randint(1, 9)
            piles = [rng.randint(1, rng.choice([5, 40, 200])) for _ in range(n)]
            h = rng.choice([n, n + 1, n + rng.randint(0, sum(piles)), sum(piles), sum(piles) + 3])
            self.check(piles, max(h, n))

    def test_99_rendimiento(self):
        """Una respuesta de 80 000 y montones de hasta 10^9: exige búsqueda binaria."""
        rng = random.Random(15)
        # Caso A: 199 montones pequeños (1 hora cada uno) y uno de 400 000 con 5 horas de margen -> k = 80 000.
        # Probar k = 1, 2, 3... hace 80 000 comprobaciones de 200 montones (segundos).
        piles = [rng.randint(1, 1000) for _ in range(199)] + [400_000]
        rng.shuffle(piles)
        h = len(piles) + 4
        with self.time_limit(0.5, "min_eating_speed con 200 montones y respuesta 80 000"):
            res = self.m.min_eating_speed(piles, h)
        self.expect(res, 80_000, piles=piles, h=h)

        # Caso B: 20 000 montones de hasta 10^9 y h = 1,5 n.
        piles = [rng.randint(1, 10**9) for _ in range(20_000)]
        h = 30_000
        expected = binary_search_reference(piles, h)
        with self.time_limit(1.2, "min_eating_speed con 20 000 montones de hasta 10^9"):
            res = self.m.min_eating_speed(piles, h)
        self.expect(res, expected, piles=piles, h=h)
