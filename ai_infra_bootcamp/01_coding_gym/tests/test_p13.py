import math
import random
import time

from _gym import SLOWDOWN, GymTestCase, brief


def brute_force(data):
    """Mediana por definición: ordena y toma el elemento central (o la media de los dos centrales)."""
    s = sorted(data)
    n = len(s)
    mid = n // 2
    return float(s[mid]) if n % 2 else (s[mid - 1] + s[mid]) / 2


class TestMedianFinder(GymTestCase):
    PROBLEM = "p13_median_finder"

    def assert_median(self, mf, data):
        """Compara find_median() con la mediana de `data` (tolerancia para flotantes) y comprueba que sea float."""
        got = mf.find_median()
        self.assertIsInstance(got, float, f"find_median debe devolver float, no {type(got).__name__}")
        want = brute_force(data)
        if not math.isclose(got, want, rel_tol=1e-12, abs_tol=1e-9):
            self.fail(f"tras añadir {brief(data)}\n  esperado: {want}\n  obtenido: {got}")

    def feed(self, data):
        """Añade `data` de uno en uno y comprueba la mediana tras cada inserción."""
        mf = self.m.MedianFinder()
        seen = []
        for x in data:
            mf.add_num(x)
            seen.append(x)
            self.assert_median(mf, seen)
        return mf

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado."""
        mf = self.m.MedianFinder()
        mf.add_num(1)
        mf.add_num(2)
        self.expect(mf.find_median(), 1.5, añadidos=[1, 2])
        mf.add_num(3)
        self.expect(mf.find_median(), 2.0, añadidos=[1, 2, 3])
        mf = self.m.MedianFinder()
        mf.add_num(5)
        self.expect(mf.find_median(), 5.0, añadidos=[5])
        mf = self.m.MedianFinder()
        mf.add_num(1.5)
        mf.add_num(2.5)
        self.expect(mf.find_median(), 2.0, añadidos=[1.5, 2.5])
        mf = self.m.MedianFinder()
        for x in (-1, -3, -2, -4):
            mf.add_num(x)
        self.expect(mf.find_median(), -2.5, añadidos=[-1, -3, -2, -4])

    def test_02_un_solo_elemento_devuelve_float(self):
        """Con un solo número devuelve ese número como float."""
        for x in (7, -7, 0, 2.5):
            mf = self.m.MedianFinder()
            mf.add_num(x)
            got = mf.find_median()
            self.assertIsInstance(got, float, f"find_median debe devolver float, no {type(got).__name__}")
            self.expect(got, float(x), añadidos=[x])

    def test_03_cantidad_par_e_impar_ordenados(self):
        """Mediana tras cada inserción en una secuencia creciente y en una decreciente."""
        self.feed(list(range(1, 12)))
        self.feed(list(range(11, 0, -1)))

    def test_04_llegada_desordenada_y_duplicados(self):
        """Orden de llegada arbitrario y valores repetidos."""
        for data in ([3, 1, 2], [5, 5, 5, 5], [10, 1, 10, 1, 10, 1], [2, 2, 1, 1, 3, 3], [4, 8, 1, 9, 2, 7, 3]):
            self.feed(data)

    def test_05_flotantes(self):
        """Valores con decimales (comparación con tolerancia)."""
        self.feed([0.1, 0.2, 0.3, 0.4, 0.5])
        self.feed([1e-9, 3e-9, 2e-9])
        self.feed([2.75, -1.25, 0.5, 9.125])

    def test_06_mezcla_de_enteros_y_flotantes(self):
        """Enteros y flotantes mezclados: la mediana par es la media de los dos centrales."""
        self.feed([1, 2.5, 4])
        self.feed([1, 2.5, 4, 10])
        self.feed([3, 3.5, 3, 2.5, 1])

    def test_07_negativos_y_valores_extremos(self):
        """Negativos, cero y valores en los extremos del rango."""
        self.feed([-10**9, 10**9, 0])
        self.feed([-10**9, -10**9, 10**9, 10**9])
        self.feed([-1, -2, -3, -4, -5, -6])

    def test_08_find_median_no_cambia_el_estado(self):
        """Llamar a find_median varias veces seguidas no altera los resultados."""
        mf = self.m.MedianFinder()
        data = []
        for x in (5, 1, 9, 3, 7, 7):
            mf.add_num(x)
            data.append(x)
            first = mf.find_median()
            for _ in range(3):
                self.expect(mf.find_median(), first, añadidos=list(data))
            self.assert_median(mf, data)

    def test_09_instancias_independientes(self):
        """Dos objetos MedianFinder no comparten estado."""
        a, b = self.m.MedianFinder(), self.m.MedianFinder()
        a.add_num(1)
        a.add_num(2)
        b.add_num(100)
        self.expect(a.find_median(), 1.5, instancia="a")
        self.expect(b.find_median(), 100.0, instancia="b")
        b.add_num(300)
        self.expect(a.find_median(), 1.5, instancia="a")
        self.expect(b.find_median(), 200.0, instancia="b")

    def test_10_contra_fuerza_bruta_aleatorio(self):
        """Cientos de flujos aleatorios (semilla fija) con consultas intercaladas."""
        rng = random.Random(31337)
        for _ in range(200):
            kind = rng.randrange(3)
            if kind == 0:
                gen = lambda: rng.randint(-5, 5)  # noqa: E731 - muchos duplicados
            elif kind == 1:
                gen = lambda: rng.randint(-10**9, 10**9)  # noqa: E731
            else:
                gen = lambda: rng.uniform(-100, 100)  # noqa: E731
            mf = self.m.MedianFinder()
            seen = []
            for _ in range(rng.randint(1, 40)):
                x = gen()
                mf.add_num(x)
                seen.append(x)
                if rng.random() < 0.7:  # a veces se añaden varios números seguidos sin consultar
                    self.assert_median(mf, seen)
            self.assert_median(mf, seen)

    def test_99_rendimiento(self):
        """120 000 inserciones, cada una seguida de una consulta: exige O(log n) + O(1)."""
        n = 120_000
        # valores n, n-1, ..., 1 (el peor caso de una lista ordenada con insort): tras k inserciones la mediana es n - (k-1)/2
        expected = [n - (k - 1) / 2 for k in range(1, n + 1)]
        got = []
        budget = 1.5 * SLOWDOWN
        t0 = time.perf_counter()
        with self.time_limit(1.5, "120 000 inserciones con una consulta cada una"):
            mf = self.m.MedianFinder()
            add, median = mf.add_num, mf.find_median
            for i, x in enumerate(range(n, 0, -1)):
                add(x)
                got.append(median())
                if i % 500 == 499 and time.perf_counter() - t0 > budget:  # corta antes de que un O(n) tarde minutos
                    self.fail(f"Demasiado lento: abortado tras {i + 1} de {n} inserciones "
                              f"(límite {budget:.2f}s). Revisa la complejidad esperada del enunciado.")
        self.assertTrue(got == expected, "alguna mediana fue incorrecta en el test grande")
