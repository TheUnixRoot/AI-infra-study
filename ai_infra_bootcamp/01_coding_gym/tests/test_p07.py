import random

from _gym import GymTestCase


def brute(height):
    """Referencia cuadrática obviamente correcta: todos los pares."""
    best = 0
    for i in range(len(height)):
        for j in range(i + 1, len(height)):
            best = max(best, min(height[i], height[j]) * (j - i))
    return best


def con_pilares(n, seed, bajo, alto):
    """Alturas aleatorias en [0, bajo] con dos pilares de altura `alto` (> 1,25·bajo) en n//10 y n - n//10.
    El óptimo es único y conocido: los dos pilares, con ancho (n - n//10) - n//10 y altura `alto`."""
    rng = random.Random(seed)
    h = [rng.randint(0, bajo) for _ in range(n)]
    p, q = n // 10, n - n // 10
    h[p] = h[q] = alto
    return h, (q - p) * alto


def escalera(n, creciente):
    """h = 1, 2, ..., n (o al revés). El óptimo es (n // 2) * (n - n // 2): cruza por el centro."""
    h = list(range(1, n + 1))
    return (h if creciente else h[::-1]), (n // 2) * (n - n // 2)


class TestContainerMostWater(GymTestCase):
    PROBLEM = "p07_container_most_water"
    _lento = False  # lo activa test_97 si falla por tiempo, para no colgar test_99 con una solución O(n²)

    def check(self, height, esperado=None):
        res = self.m.max_area(list(height))
        self.expect(res, brute(height) if esperado is None else esperado, height=height)

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado."""
        self.check([1, 8, 6, 2, 5, 4, 8, 3, 7], 49)
        self.check([1, 1], 1)
        self.check([4, 3, 2, 1, 4], 16)
        self.check([1, 2, 1], 2)

    def test_02_menos_de_dos_lineas(self):
        """Lista vacía o una sola línea: no hay contenedor, el área es 0."""
        self.check([], 0)
        self.check([5], 0)

    def test_03_alturas_cero(self):
        """Líneas de altura 0 no contienen agua."""
        self.check([0, 0], 0)
        self.check([0, 5], 0)
        self.check([0, 0, 0], 0)
        self.check([5, 0, 0, 0, 5], 20)

    def test_04_dos_lineas(self):
        """Con dos líneas el área es min(alturas) × 1."""
        self.check([3, 7], 3)
        self.check([7, 3], 3)
        self.check([100_000, 100_000], 100_000)

    def test_05_monotonas(self):
        """Alturas crecientes y decrecientes: el óptimo cruza por el centro."""
        self.check([1, 2, 3, 4, 5], 6)
        self.check([5, 4, 3, 2, 1], 6)
        self.check([1, 2, 3, 4, 5, 6], 9)

    def test_06_el_optimo_no_siempre_usa_los_extremos(self):
        """El mejor contenedor puede estar en el interior; el ancho máximo no siempre gana."""
        self.check([1, 1000, 1000, 1], 1000)
        self.check([2, 3, 4, 5, 18, 17, 6], 17)
        self.check([1, 3, 2, 5, 25, 24, 5], 24)

    def test_07_no_modifica_la_entrada(self):
        """No debe mutar la lista de entrada."""
        data = [1, 8, 6, 2, 5, 4, 8, 3, 7]
        self.m.max_area(data)
        self.assertEqual(data, [1, 8, 6, 2, 5, 4, 8, 3, 7], "max_area no debe modificar height")

    def test_08_contra_fuerza_bruta(self):
        """500 entradas pseudoaleatorias (semilla fija) contra la versión cuadrática."""
        rng = random.Random(707)
        for _ in range(500):
            height = [rng.randint(0, 20) for _ in range(rng.randint(0, 12))]
            self.check(height)

    def test_97_rendimiento_cuadratico(self):
        """n = 6 000 (escalera y pilares): probar todos los pares (O(n²)) no termina a tiempo."""
        casos = [
            ("escalera creciente", *escalera(6_000, True)),
            ("pilares lejanos", *con_pilares(6_000, 97, 5_000, 10_000)),
        ]
        for nombre, height, esperado in casos:
            data = list(height)
            try:
                with self.time_limit(0.05, f"max_area con 6 000 alturas ({nombre})"):
                    res = self.m.max_area(data)
            except AssertionError:
                type(self)._lento = True
                raise
            self.expect(res, esperado, caso=nombre)

    def test_99_rendimiento(self):
        """n = 100 000 (escalera y pilares): exige O(n)."""
        if type(self)._lento:
            self.fail("No se ejecuta con n = 100 000: tu solución ya falló el test de n = 6 000 por tiempo.")
        casos = [
            ("escalera decreciente", *escalera(100_000, False)),
            ("pilares lejanos", *con_pilares(100_000, 99, 50_000, 100_000)),
            ("todo igual", [7] * 100_000, 7 * 99_999),
        ]
        for nombre, height, esperado in casos:
            data = list(height)
            with self.time_limit(0.25, f"max_area con 100 000 alturas ({nombre})"):
                res = self.m.max_area(data)
            self.expect(res, esperado, caso=nombre)
