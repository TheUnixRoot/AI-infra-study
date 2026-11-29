import random

from _gym import GymTestCase, brief


def brute_merge(intervals):
    """Oráculo independiente: fusiona pares solapados hasta alcanzar un punto fijo (O(n³), solo para listas pequeñas)."""
    items = [list(iv) for iv in intervals]
    changed = True
    while changed:
        changed = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if a[0] <= b[1] and b[0] <= a[1]:  # se solapan o se tocan
                    items[i] = [min(a[0], b[0]), max(a[1], b[1])]
                    del items[j]
                    changed = True
                    break
            if changed:
                break
    return sorted(items)


def clustered_intervals(rng, clusters, per_cluster):
    """`clusters` bloques [20c, 20c+10] (separados por huecos) cubiertos por `per_cluster` trozos solapados o contiguos.
    El resultado correcto de fusionar es exactamente [[20c, 20c+10] for c in range(clusters)]."""
    out = []
    for c in range(clusters):
        a, b = 20 * c, 20 * c + 10
        points = [a] + sorted(rng.sample(range(a + 1, b), per_cluster - 1)) + [b]
        for j in range(per_cluster):
            s, e = points[j], points[j + 1]
            if rng.random() < 0.5:
                s = max(a, s - rng.randint(0, 3))
            if rng.random() < 0.5:
                e = min(b, e + rng.randint(0, 3))
            out.append([s, e])
    rng.shuffle(out)
    return out


class TestMergeIntervals(GymTestCase):
    PROBLEM = "p23_merge_intervals"

    def check(self, intervals, expected):
        data = [list(iv) for iv in intervals]
        res = self.m.merge(data)
        self.expect(res, expected, intervals=intervals)

    def test_01_ejemplos_del_enunciado(self):
        """Los cuatro ejemplos del enunciado."""
        self.check([[1, 3], [2, 6], [8, 10], [15, 18]], [[1, 6], [8, 10], [15, 18]])
        self.check([[1, 4], [4, 5]], [[1, 5]])
        self.check([[1, 4], [0, 4]], [[0, 4]])
        self.check([[1, 4], [2, 3]], [[1, 4]])

    def test_02_vacio_y_un_intervalo(self):
        """Lista vacía, un solo intervalo e intervalos de longitud cero."""
        self.check([], [])
        self.check([[1, 2]], [[1, 2]])
        self.check([[5, 5]], [[5, 5]])
        self.check([[5, 5], [5, 5]], [[5, 5]])
        self.check([[1, 5], [5, 5]], [[1, 5]])
        self.check([[1, 2], [3, 3]], [[1, 2], [3, 3]])

    def test_03_entrada_sin_ordenar(self):
        """La entrada llega desordenada: el resultado sale ordenado por inicio."""
        self.check([[8, 10], [1, 3], [15, 18], [2, 6]], [[1, 6], [8, 10], [15, 18]])
        self.check([[15, 18], [8, 10], [2, 6], [1, 3]], [[1, 6], [8, 10], [15, 18]])
        self.check([[5, 6], [3, 4], [1, 2]], [[1, 2], [3, 4], [5, 6]])

    def test_04_extremos_que_se_tocan(self):
        """Compartir un extremo fusiona; un hueco de 1 no."""
        self.check([[1, 2], [2, 3], [3, 4]], [[1, 4]])
        self.check([[1, 2], [3, 4]], [[1, 2], [3, 4]])
        self.check([[3, 4], [1, 2], [2, 3]], [[1, 4]])
        self.check([[1, 2], [2, 2], [2, 3]], [[1, 3]])

    def test_05_intervalos_contenidos(self):
        """Los intervalos contenidos en otro desaparecen (el fin no es siempre el del último)."""
        self.check([[1, 10], [2, 3], [4, 5], [6, 7]], [[1, 10]])
        self.check([[1, 2], [3, 4], [5, 6], [0, 10]], [[0, 10]])
        self.check([[1, 10], [2, 3]], [[1, 10]])  # el segundo termina antes: el fin debe seguir siendo 10
        self.check([[1, 4], [2, 3], [3, 6]], [[1, 6]])

    def test_06_duplicados_y_mismo_inicio_o_fin(self):
        """Intervalos repetidos o con el mismo inicio/fin."""
        self.check([[1, 3], [1, 3], [1, 3]], [[1, 3]])
        self.check([[1, 5], [1, 2], [1, 9]], [[1, 9]])
        self.check([[1, 9], [5, 9], [7, 9]], [[1, 9]])
        self.check([[2, 3], [2, 3], [5, 6], [5, 6]], [[2, 3], [5, 6]])

    def test_07_negativos_y_valores_grandes(self):
        """Extremos negativos y de hasta 10^9."""
        self.check([[-5, -1], [-3, 2], [4, 6]], [[-5, 2], [4, 6]])
        self.check([[-10**9, 0], [0, 10**9]], [[-10**9, 10**9]])
        self.check([[10**9 - 1, 10**9], [-10**9, -10**9]], [[-10**9, -10**9], [10**9 - 1, 10**9]])

    def test_08_cadenas_de_fusiones(self):
        """Una fusión puede arrastrar a muchos intervalos (la salida de uno enlaza con el siguiente)."""
        self.check([[1, 3], [3, 5], [5, 7], [7, 9]], [[1, 9]])
        self.check([[1, 3], [2, 4], [3, 5], [4, 6]], [[1, 6]])
        self.check([[1, 3], [2, 4], [6, 8], [7, 9], [11, 12]], [[1, 4], [6, 9], [11, 12]])

    def test_09_no_modifica_ni_comparte_listas_con_la_entrada(self):
        """No muta `intervals` (orden ni listas internas) ni devuelve listas de la entrada."""
        data = [[8, 10], [1, 3], [2, 6], [15, 18]]
        snapshot = [list(iv) for iv in data]
        res = self.m.merge(data)
        self.assertEqual(data, snapshot, "merge no debe modificar intervals (¿has hecho intervals.sort() o editado una lista interna?)")
        for item in res:
            self.assertIsInstance(item, list, "cada intervalo del resultado debe ser una lista [start, end]")
            self.assertEqual(len(item), 2)
        for item in res:  # si el resultado comparte listas con la entrada, esto la corrompe
            item[0] -= 1000
            item[1] += 1000
        self.assertEqual(data, snapshot, "el resultado comparte listas con la entrada: crea listas nuevas [start, end]")
        single = [[1, 2]]
        res = self.m.merge(single)
        res[0][0] = 99
        self.assertEqual(single, [[1, 2]], "el resultado comparte listas con la entrada: crea listas nuevas [start, end]")

    def test_10_contra_oraculo_aleatorio(self):
        """Listas aleatorias pequeñas (semilla fija) comparadas con un oráculo de fusión por punto fijo."""
        rng = random.Random(2310)
        sizes = set()
        for _ in range(400):
            n = rng.randint(0, 12)
            intervals = []
            for _ in range(n):
                s = rng.randint(-5, 25)
                intervals.append([s, s + rng.randint(0, 6)])
            expected = brute_merge(intervals)
            sizes.add(len(expected))
            self.check(intervals, expected)
        self.assertGreater(len(sizes), 3)  # sanidad del propio test: salen resultados de tamaños variados

    def test_99_rendimiento(self):
        """160 000 intervalos desordenados: exige ordenar (O(n log n)), no comparar todos con todos."""
        rng = random.Random(9923)
        # etapa 1: 4 000 intervalos disjuntos barajados (un algoritmo O(n²) tarda varios segundos)
        data = [[3 * i, 3 * i + 1] for i in range(4000)]
        rng.shuffle(data)
        with self.time_limit(0.3, "4 000 intervalos disjuntos"):
            res = self.m.merge(data)
        self.expect(res, [[3 * i, 3 * i + 1] for i in range(4000)], intervals="4000 disjuntos barajados")
        # etapa 2: tamaño máximo: 40 000 bloques cubiertos cada uno por 4 trozos solapados o contiguos
        data = clustered_intervals(rng, 40_000, 4)
        expected = [[20 * c, 20 * c + 10] for c in range(40_000)]
        with self.time_limit(2.0, "160 000 intervalos"):
            res = self.m.merge(data)
        self.expect(len(res), len(expected), intervals="160000 intervalos en 40000 bloques")
        self.assertEqual(res, expected, f"resultado incorrecto con 160 000 intervalos (primeros: {brief(res[:3])})")
