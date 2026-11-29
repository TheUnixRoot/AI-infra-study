import random

from _gym import GymTestCase, brief

INF = float("inf")


def floyd_warshall_delay(times, n, k):
    """Oráculo independiente O(n³) para grafos pequeños."""
    dist = [[INF] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0
    for u, v, w in times:
        dist[u - 1][v - 1] = min(dist[u - 1][v - 1], w)
    for m in range(n):
        for i in range(n):
            for j in range(n):
                if dist[i][m] + dist[m][j] < dist[i][j]:
                    dist[i][j] = dist[i][m] + dist[m][j]
    worst = max(dist[k - 1])
    return -1 if worst == INF else worst


def backbone_graph(rng, n, extra):
    """Grafo con respuesta conocida n-1: una espina 1->2->...->n de peso 1 (etiquetas barajadas) más aristas
    "de relleno" que nunca acortan nada (las que avanzan pesan >= salto; las que retroceden, >= 1)."""
    perm = list(range(1, n + 1))
    rng.shuffle(perm)
    times = [[perm[i], perm[i + 1], 1] for i in range(n - 1)]
    for _ in range(extra):
        i, j = rng.randrange(n), rng.randrange(n)
        if i < j:
            w = (j - i) + rng.randint(0, 5)
        elif i > j:
            w = rng.randint(1, 100)
        else:
            w = rng.randint(0, 100)  # bucle
        times.append([perm[i], perm[j], w])
    rng.shuffle(times)
    return times, perm[0]


class TestNetworkDelayTime(GymTestCase):
    PROBLEM = "p21_network_delay_time"

    def check(self, times, n, k, expected):
        snapshot = [list(t) for t in times]
        self.expect(self.m.network_delay_time(times, n, k), expected, times=snapshot, n=n, k=k)

    def test_01_ejemplos_del_enunciado(self):
        """Los cuatro ejemplos del enunciado."""
        self.check([[2, 1, 1], [2, 3, 1], [3, 4, 1]], 4, 2, 2)
        self.check([[1, 2, 1]], 2, 1, 1)
        self.check([[1, 2, 1]], 2, 2, -1)
        self.check([[1, 2, 10], [1, 3, 1], [3, 2, 1]], 3, 1, 2)

    def test_02_un_solo_nodo(self):
        """n = 1: la señal ya está en todas partes (0), con o sin bucles."""
        self.check([], 1, 1, 0)
        self.check([[1, 1, 5]], 1, 1, 0)

    def test_03_nodos_inalcanzables(self):
        """Un nodo inalcanzable (aislado o por sentido de la arista) devuelve -1."""
        self.check([[1, 2, 1]], 3, 1, -1)  # el 3 no tiene aristas
        self.check([[2, 1, 4]], 2, 1, -1)  # la arista va en sentido contrario
        self.check([[1, 2, 1], [3, 4, 1]], 4, 1, -1)  # dos componentes
        self.check([], 3, 2, -1)
        self.check([[2, 1, 1], [3, 1, 1]], 3, 1, -1)

    def test_04_camino_mas_corto_no_es_el_de_menos_aristas(self):
        """El camino de menor peso puede tener más aristas que otro más caro."""
        self.check([[1, 2, 10], [1, 3, 1], [3, 4, 1], [4, 2, 1]], 4, 1, 3)
        self.check([[1, 2, 100], [1, 3, 10], [3, 4, 10], [4, 5, 10], [5, 2, 10]], 5, 1, 40)
        self.check([[1, 4, 7], [1, 2, 1], [2, 3, 1], [3, 4, 1]], 4, 1, 3)

    def test_05_aristas_de_peso_cero(self):
        """Hay aristas de peso 0 (válidas) y la respuesta puede ser 0."""
        self.check([[1, 2, 0], [2, 3, 0]], 3, 1, 0)
        self.check([[1, 2, 0], [2, 3, 5], [1, 3, 9]], 3, 1, 5)
        self.check([[1, 2, 5], [2, 3, 0], [3, 1, 0]], 3, 1, 5)
        self.check([[1, 2, 5], [2, 3, 0], [3, 1, 0]], 3, 2, 0)

    def test_06_ciclos_y_aristas_paralelas(self):
        """Grafos con ciclos, aristas paralelas (gana la más barata) y bucles."""
        self.check([[1, 2, 3], [1, 2, 1], [2, 1, 1], [2, 3, 2], [3, 1, 1]], 3, 1, 3)
        self.check([[1, 1, 1], [1, 2, 4], [2, 2, 0], [2, 1, 1]], 2, 1, 4)
        self.check([[1, 2, 2], [2, 3, 2], [3, 1, 2], [3, 4, 1]], 4, 3, 4)

    def test_07_el_resultado_es_el_maximo_no_la_suma(self):
        """La respuesta es la mayor de las distancias mínimas, no la suma ni la del camino más largo."""
        self.check([[1, 2, 3], [1, 3, 7], [1, 4, 5]], 4, 1, 7)
        self.check([[3, 1, 2], [3, 2, 9], [1, 2, 4], [2, 4, 1]], 4, 3, 7)  # 3->1->2 (6) mejor que 3->2 (9)
        self.check([[1, 2, 1], [1, 3, 1], [2, 4, 1], [3, 4, 1], [4, 5, 1]], 5, 1, 3)

    def test_08_origen_distinto_de_uno(self):
        """El origen k puede ser cualquier nodo, incluido el último."""
        self.check([[5, 4, 1], [4, 3, 1], [3, 2, 1], [2, 1, 1]], 5, 5, 4)
        self.check([[5, 4, 1], [4, 3, 1], [3, 2, 1], [2, 1, 1]], 5, 1, -1)
        self.check([[1, 3, 2], [3, 5, 2], [2, 4, 1]], 5, 3, -1)

    def test_09_contra_floyd_warshall_aleatorio(self):
        """Grafos aleatorios pequeños (semilla fija) comparados con Floyd-Warshall."""
        rng = random.Random(2109)
        results = set()
        for _ in range(400):
            n = rng.randint(1, 8)
            count = rng.randint(0, 22)
            times = [[rng.randint(1, n), rng.randint(1, n), rng.randint(0, 9)] for _ in range(count)]
            k = rng.randint(1, n)
            expected = floyd_warshall_delay(times, n, k)
            results.add(expected == -1)
            self.check(times, n, k, expected)
        self.assertEqual(results, {True, False})  # sanidad del propio test: salen casos alcanzables e inalcanzables

    def test_99_rendimiento(self):
        """20 000 nodos y 100 000 aristas: exige Dijkstra con heap, O(E log V)."""
        rng = random.Random(9921)
        # etapa 1: grafo mediano (un Dijkstra O(V²) tarda segundos aquí)
        times, k = backbone_graph(rng, 3000, 9000)
        with self.time_limit(0.3, "grafo de 3 000 nodos y 12 000 aristas"):
            res = self.m.network_delay_time(times, 3000, k)
        self.expect(res, 2999, n=3000, aristas=len(times))
        # etapa 2: tamaño máximo
        times, k = backbone_graph(rng, 20_000, 80_001)
        with self.time_limit(1.5, "grafo de 20 000 nodos y 100 000 aristas"):
            res = self.m.network_delay_time(times, 20_000, k)
        self.expect(res, 19_999, n=20_000, aristas=len(times))
        # un nodo sin aristas (el 20 000): -1, y también debe ser rápido
        times, k = backbone_graph(rng, 19_999, 80_000)
        with self.time_limit(1.5, "grafo de 20 000 nodos con un nodo aislado"):
            res = self.m.network_delay_time(times, 20_000, k)
        self.expect(res, -1, n=20_000, aristas=len(times))
