import random

from _gym import GymTestCase


def valid_starts(gas, cost):
    """Oráculo independiente: simula la vuelta desde cada estación (O(n²)); devuelve todas las salidas válidas."""
    n = len(gas)
    out = []
    for s in range(n):
        tank = 0
        for k in range(n):
            i = (s + k) % n
            tank += gas[i] - cost[i]
            if tank < 0:
                break
        else:
            out.append(s)
    return out


class TestGasStation(GymTestCase):
    PROBLEM = "p25_gas_station"

    def check(self, gas, cost, expected):
        self.expect(self.m.can_complete_circuit(list(gas), list(cost)), expected, gas=gas, cost=cost)

    def test_01_ejemplos_del_enunciado(self):
        """Los cuatro ejemplos del enunciado."""
        self.check([1, 2, 3, 4, 5], [3, 4, 5, 1, 2], 3)
        self.check([2, 3, 4], [3, 4, 3], -1)
        self.check([5], [4], 0)
        self.check([3, 1, 1], [1, 2, 2], 0)

    def test_02_una_estacion(self):
        """Con una sola estación basta comparar carga y coste (incluido el empate)."""
        self.check([0], [0], 0)
        self.check([4], [4], 0)
        self.check([3], [4], -1)

    def test_03_sin_solucion(self):
        """Si el combustible total no llega para el coste total, devuelve -1."""
        self.check([1, 1, 1], [1, 1, 2], -1)
        self.check([0, 0, 0, 0], [0, 0, 1, 0], -1)
        self.check([4, 0, 0], [1, 1, 3], -1)

    def test_04_salida_en_los_extremos(self):
        """La salida puede ser la primera o la última estación."""
        self.check([5, 1, 1, 1], [1, 2, 2, 2], 0)
        self.check([1, 1, 1, 5], [2, 2, 2, 1], 3)
        self.check([0, 0, 0, 3], [1, 1, 1, 0], 3)

    def test_05_depositos_que_bajan_a_cero(self):
        """Llegar con el depósito exactamente a 0 está permitido (en mitad y al final de la vuelta)."""
        self.check([2, 0, 1], [2, 1, 0], 2)
        self.check([1, 2, 0, 3], [1, 2, 3, 0], 3)

    def test_06_un_tramo_negativo_no_descarta_lo_que_viene(self):
        """Tras quedarte sin combustible, la salida correcta puede estar justo después."""
        self.check([3, 1, 2, 0, 4], [1, 4, 1, 3, 0], 4)
        self.check([2, 0, 0, 8], [1, 3, 3, 2], 3)

    def test_07_no_modifica_la_entrada(self):
        """No muta `gas` ni `cost`."""
        gas, cost = [1, 2, 3, 4, 5], [3, 4, 5, 1, 2]
        self.m.can_complete_circuit(gas, cost)
        self.assertEqual((gas, cost), ([1, 2, 3, 4, 5], [3, 4, 5, 1, 2]), "can_complete_circuit no debe modificar gas ni cost")

    def test_08_contra_oraculo_aleatorio(self):
        """Circuitos aleatorios pequeños (semilla fija) comparados con la simulación desde cada estación."""
        rng = random.Random(2525)
        seen = set()
        checked = 0
        while checked < 400:
            n = rng.randint(1, 9)
            gas = [rng.randint(0, 6) for _ in range(n)]
            cost = [rng.randint(0, 6) for _ in range(n)]
            starts = valid_starts(gas, cost)
            if len(starts) > 1:  # el enunciado garantiza solución única
                continue
            expected = starts[0] if starts else -1
            seen.add(expected >= 0)
            self.check(gas, cost, expected)
            checked += 1
        self.assertEqual(seen, {True, False})  # sanidad del propio test: hay casos con y sin solución

    def test_99_rendimiento(self):
        """500 000 estaciones: exige una sola pasada O(n), no simular desde cada estación."""
        # etapa 1: desde cada salida i < n-1 se avanza hasta la estación n-2 antes de fallar (la simulación es O(n²))
        n = 5000
        gas, cost = [1] * n, [1] * n
        cost[n - 2], gas[n - 1] = 2, 2
        with self.time_limit(0.3, "5 000 estaciones"):
            res = self.m.can_complete_circuit(gas, cost)
        self.expect(res, n - 1, gas="5000 estaciones (salida en la última)")
        # etapa 2: tamaño máximo; el único déficit está justo antes de la salida k, así que solo k es válida
        n = 500_000
        k = (2 * n) // 3
        gas, cost = [3] * n, [3] * n
        cost[k - 1], gas[k] = 4, 4
        with self.time_limit(1.5, "500 000 estaciones"):
            res = self.m.can_complete_circuit(gas, cost)
        self.expect(res, k, gas="500000 estaciones")
        cost[0] += 1  # ahora el total no alcanza
        with self.time_limit(1.5, "500 000 estaciones sin solución"):
            res = self.m.can_complete_circuit(gas, cost)
        self.expect(res, -1, gas="500000 estaciones sin solución")
