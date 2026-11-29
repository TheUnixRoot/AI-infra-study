import random

from _gym import GymTestCase


def brute_force(temps):
    """Referencia O(n²): para cada día, busca el primer día posterior estrictamente más cálido."""
    out = [0] * len(temps)
    for i in range(len(temps)):
        for j in range(i + 1, len(temps)):
            if temps[j] > temps[i]:
                out[i] = j - i
                break
    return out


class TestDailyTemperatures(GymTestCase):
    PROBLEM = "p11_daily_temperatures"

    def check(self, temps):
        """Llama con una copia, valida el tipo y compara con la referencia lenta."""
        res = self.m.daily_temperatures(list(temps))
        self.assertIsInstance(res, list, "debes devolver una lista")
        self.expect(res, brute_force(temps), temperatures=temps)

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado."""
        self.expect(self.m.daily_temperatures([73, 74, 75, 71, 69, 72, 76, 73]), [1, 1, 4, 2, 1, 1, 0, 0],
                    temperatures=[73, 74, 75, 71, 69, 72, 76, 73])
        self.expect(self.m.daily_temperatures([30, 40, 50, 60]), [1, 1, 1, 0], temperatures=[30, 40, 50, 60])
        self.expect(self.m.daily_temperatures([30, 60, 90]), [1, 1, 0], temperatures=[30, 60, 90])
        self.expect(self.m.daily_temperatures([70, 70, 70]), [0, 0, 0], temperatures=[70, 70, 70])
        self.expect(self.m.daily_temperatures([]), [], temperatures=[])

    def test_02_vacia_y_un_elemento(self):
        """Lista vacía y lista de un solo día."""
        self.expect(self.m.daily_temperatures([]), [], temperatures=[])
        self.expect(self.m.daily_temperatures([55]), [0], temperatures=[55])

    def test_03_monotonas(self):
        """Listas estrictamente crecientes y estrictamente decrecientes."""
        self.expect(self.m.daily_temperatures([1, 2, 3, 4, 5]), [1, 1, 1, 1, 0], temperatures=[1, 2, 3, 4, 5])
        self.expect(self.m.daily_temperatures([5, 4, 3, 2, 1]), [0, 0, 0, 0, 0], temperatures=[5, 4, 3, 2, 1])

    def test_04_igual_no_es_mas_calido(self):
        """Las temperaturas iguales no cuentan como 'más cálido'."""
        self.expect(self.m.daily_temperatures([70, 70, 71]), [2, 1, 0], temperatures=[70, 70, 71])
        self.expect(self.m.daily_temperatures([70, 71, 71, 70, 72]), [1, 3, 2, 1, 0], temperatures=[70, 71, 71, 70, 72])
        self.expect(self.m.daily_temperatures([5, 5, 5, 5]), [0, 0, 0, 0], temperatures=[5, 5, 5, 5])

    def test_05_respuesta_lejana_y_dias_sin_respuesta(self):
        """Una subida lejana resuelve muchos días a la vez; los últimos días quedan en 0."""
        self.expect(self.m.daily_temperatures([50, 40, 30, 20, 10, 60]), [5, 4, 3, 2, 1, 0],
                    temperatures=[50, 40, 30, 20, 10, 60])
        self.expect(self.m.daily_temperatures([60, 50, 40, 70, 30, 20]), [3, 2, 1, 0, 0, 0],
                    temperatures=[60, 50, 40, 70, 30, 20])

    def test_06_negativos_y_valores_extremos(self):
        """Negativos, cero y valores muy grandes (no asumas el rango 30..100)."""
        self.check([-5, -10, 0, 10**9, -10**9, 5])
        self.check([0, -1, -2, -1, 0, 1])
        self.check([10**9, 10**9 - 1, 10**9, -10**9])

    def test_07_no_modifica_la_entrada_y_devuelve_lista_nueva(self):
        """No muta la lista de entrada y devuelve una lista distinta."""
        data = [73, 74, 75, 71, 69, 72, 76, 73]
        res = self.m.daily_temperatures(data)
        self.assertEqual(data, [73, 74, 75, 71, 69, 72, 76, 73], "daily_temperatures no debe modificar la entrada")
        self.assertIsNot(res, data, "debes devolver una lista nueva")

    def test_08_contra_fuerza_bruta_aleatorio(self):
        """Cientos de listas aleatorias (semilla fija) frente a la referencia O(n²)."""
        rng = random.Random(2024)
        for _ in range(400):
            n = rng.randrange(0, 40)
            lo, hi = rng.choice([(0, 3), (30, 100), (-20, 40), (-10**9, 10**9)])
            self.check([rng.randint(lo, hi) for _ in range(n)])

    def test_99_rendimiento(self):
        """n = 200 000 con muchas esperas largas: exige O(n)."""
        # 10 "escaleras" de 40 bloques de 500 días: el bloque j son 499 días a `base` y uno a `base + 1`, con base = 20 + 2j.
        # Cada día frío espera hasta el final de su bloque (fuerza bruta: ~5·10^7 comparaciones); n = 200 000.
        block, steps, stairs = 500, 40, 10
        temps, expected = [], []
        for _ in range(stairs):
            for j in range(steps):
                base = 20 + 2 * j
                temps += [base] * (block - 1) + [base + 1]
                # el día `base` en la posición p espera block-1-p días; el día `base + 1` solo ve algo más cálido
                # (el primer día del bloque siguiente) si no es el último bloque de la escalera
                expected += list(range(block - 1, 0, -1)) + [1 if j < steps - 1 else 0]
        with self.time_limit(0.6, "daily_temperatures con 200 000 días"):
            res = self.m.daily_temperatures(temps)
        self.assertEqual(len(res), len(temps), "la salida debe tener un valor por día")
        self.assertTrue(res == expected, "resultado incorrecto en la lista grande (n = 200 000)")
