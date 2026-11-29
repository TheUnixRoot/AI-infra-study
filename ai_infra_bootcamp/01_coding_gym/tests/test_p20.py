import random
from collections import deque

from _gym import GymTestCase, brief


def kahn_acyclic(n, prereqs):
    """Oráculo independiente: True si el grafo de dependencias no tiene ciclos."""
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for a, b in prereqs:
        adj[b].append(a)
        indeg[a] += 1
    queue = deque(i for i in range(n) if indeg[i] == 0)
    seen = 0
    while queue:
        u = queue.popleft()
        seen += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return seen == n


def shuffled_edges(rng, n, count, perm):
    """`count` aristas distintas que respetan el orden `perm` (DAG): perm[i] debe ir antes que perm[j] con i < j."""
    edges = set()
    while len(edges) < count:
        i, j = rng.randrange(n), rng.randrange(n)
        if i < j:
            edges.add((i, j))
    pairs = [[perm[j], perm[i]] for i, j in edges]  # [a, b]: a depende de b
    rng.shuffle(pairs)
    return pairs


class TestCourseScheduleOrder(GymTestCase):
    PROBLEM = "p20_course_schedule_order"

    def validate(self, n, prereqs, order):
        """El orden es una permutación de 0..n-1 y respeta todas las dependencias."""
        self.assertIsInstance(order, list, "debes devolver una lista (con el orden, o [] si hay ciclo)")
        self.assertEqual(len(order), n, f"el orden debe contener las {n} tareas exactamente una vez; tiene {len(order)}")
        if len(set(order)) != n or min(order) < 0 or max(order) >= n:
            self.fail(f"el orden debe ser una permutación de 0..{n - 1} (sin repetidos ni ausentes): {brief(order)}")
        pos = [0] * n
        for i, c in enumerate(order):
            pos[c] = i
        for a, b in prereqs:
            if pos[b] >= pos[a]:
                self.fail(
                    f"orden inválido: la tarea {a} depende de {b}, pero {b} aparece en la posición {pos[b]} "
                    f"y {a} en la {pos[a]}\n  orden devuelto: {brief(order)}"
                )

    def check_ok(self, n, prereqs):
        original = [list(p) for p in prereqs]
        order = self.m.find_order(n, prereqs)
        if order == [] and n > 0:
            self.fail(f"con num_courses={n}, prerequisites={brief(original)}\n  hay un orden válido pero devolviste []")
        self.validate(n, original, order)

    def check_cycle(self, n, prereqs):
        original = [list(p) for p in prereqs]
        self.expect(self.m.find_order(n, prereqs), [], num_courses=n, prerequisites=original)

    def test_01_ejemplos_del_enunciado(self):
        """Los cuatro ejemplos del enunciado."""
        self.expect(self.m.find_order(2, [[1, 0]]), [0, 1], num_courses=2, prerequisites=[[1, 0]])
        self.check_ok(4, [[1, 0], [2, 0], [3, 1], [3, 2]])
        self.check_cycle(2, [[1, 0], [0, 1]])
        self.check_ok(3, [])

    def test_02_sin_prerrequisitos(self):
        """Sin dependencias: cualquier permutación vale, pero deben salir todas las tareas."""
        self.expect(self.m.find_order(1, []), [0], num_courses=1, prerequisites=[])
        self.check_ok(5, [])

    def test_03_ciclos(self):
        """Ciclos de distinto tamaño, autodependencias y ciclos aislados del resto del grafo."""
        self.check_cycle(1, [[0, 0]])
        self.check_cycle(3, [[0, 1], [1, 2], [2, 0]])
        self.check_cycle(5, [[1, 0], [2, 1], [3, 2], [2, 3]])  # el ciclo 2↔3 cuelga de la tarea 0; la 4 está libre
        self.check_cycle(6, [[1, 0], [2, 1], [4, 3], [5, 4], [3, 5]])  # un componente acíclico y otro con ciclo
        self.check_cycle(4, [[1, 0], [2, 1], [3, 2], [1, 3]])  # ciclo que no incluye la tarea 0

    def test_04_pares_repetidos(self):
        """El mismo par repetido varias veces no debe bloquear el orden."""
        self.check_ok(2, [[1, 0], [1, 0]])
        self.check_ok(3, [[1, 0], [1, 0], [2, 1], [2, 1], [2, 0]])
        self.check_cycle(2, [[1, 0], [1, 0], [0, 1]])

    def test_05_componentes_desconectados(self):
        """Todas las tareas deben aparecer aunque haya componentes sin relación."""
        self.check_ok(6, [[1, 0], [3, 2]])  # la 4 y la 5 están sueltas
        self.check_ok(7, [[6, 5], [5, 4], [2, 1]])
        self.check_ok(8, [[7, 0], [6, 1], [5, 2], [4, 3]])

    def test_06_cadenas_y_diamantes(self):
        """Cadena larga (orden único) y grafos en diamante."""
        self.expect(self.m.find_order(6, [[5, 4], [4, 3], [3, 2], [2, 1], [1, 0]]), [0, 1, 2, 3, 4, 5], num_courses=6)
        self.expect(self.m.find_order(6, [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]), [5, 4, 3, 2, 1, 0], num_courses=6)
        self.check_ok(7, [[1, 0], [2, 0], [3, 1], [3, 2], [4, 3], [5, 3], [6, 4], [6, 5]])
        self.check_ok(5, [[4, 0], [4, 1], [4, 2], [4, 3]])  # muchas dependencias de una sola tarea
        self.check_ok(5, [[1, 0], [2, 0], [3, 0], [4, 0]])  # una tarea de la que dependen muchas

    def test_07_no_modifica_prerequisites(self):
        """No debe modificar la lista `prerequisites` (ni sus pares internos)."""
        prereqs = [[1, 0], [2, 0], [3, 1], [3, 2]]
        snapshot = [list(p) for p in prereqs]
        self.m.find_order(4, prereqs)
        self.assertEqual(prereqs, snapshot, "find_order no debe modificar prerequisites")

    def test_08_aleatorio_contra_oraculo(self):
        """Grafos aleatorios (semilla fija): [] si y solo si hay ciclo; si no, un orden válido."""
        rng = random.Random(2008)
        cyclic = acyclic = 0
        for _ in range(400):
            n = rng.randint(1, 9)
            count = rng.randint(0, 14)
            prereqs = [[rng.randrange(n), rng.randrange(n)] for _ in range(count)]
            if rng.random() < 0.5:  # la mitad de los casos: DAG garantizado (aristas coherentes con una permutación)
                perm = list(range(n))
                rng.shuffle(perm)
                rank = {c: i for i, c in enumerate(perm)}
                prereqs = [[a, b] if rank[b] < rank[a] else [b, a] for a, b in prereqs if a != b]
            if kahn_acyclic(n, prereqs):
                acyclic += 1
                self.check_ok(n, prereqs)
            else:
                cyclic += 1
                self.check_cycle(n, prereqs)
        self.assertGreater(cyclic, 60)  # sanidad del propio test: hay casos de ambos tipos
        self.assertGreater(acyclic, 60)

    def test_99_rendimiento(self):
        """Cadenas de miles de tareas y un DAG de 100 000 nodos / 200 000 aristas: exige O(V + E) iterativo."""
        rng = random.Random(9920)

        def chain(n):
            perm = list(range(n))
            rng.shuffle(perm)
            pairs = [[perm[i + 1], perm[i]] for i in range(n - 1)]  # perm[i] antes que perm[i+1]
            rng.shuffle(pairs)
            return perm, pairs

        # etapa 1: cadena de 4 000 tareas (recursión profunda y algoritmos O(V·E) fallan aquí)
        perm, pairs = chain(4000)
        try:
            with self.time_limit(0.4, "cadena de 4 000 tareas"):
                order = self.m.find_order(4000, pairs)
        except RecursionError:
            self.fail("RecursionError: hay cadenas de miles de dependencias; evita la recursión profunda (usa Kahn)")
        self.expect(order, perm, num_courses=4000, prerequisites="cadena de 4000 con etiquetas barajadas")
        # etapa 2: la misma cadena cerrada en ciclo
        pairs.append([perm[0], perm[-1]])
        with self.time_limit(0.4, "cadena de 4 000 tareas con ciclo"):
            order = self.m.find_order(4000, pairs)
        self.expect(order, [], num_courses=4000, prerequisites="cadena de 4000 cerrada en ciclo")
        # etapa 3: DAG grande aleatorio
        n = 100_000
        perm = list(range(n))
        rng.shuffle(perm)
        pairs = shuffled_edges(rng, n, 200_000, perm)
        with self.time_limit(2.0, "DAG de 100 000 nodos y 200 000 aristas"):
            order = self.m.find_order(n, pairs)
        self.validate(n, pairs, order)
        # etapa 4: muchísimas tareas listas a la vez (una cola con list.pop(0) es cuadrática)
        n = 200_000
        pairs = [[100_000 + i, i] for i in range(100_000)]
        rng.shuffle(pairs)
        with self.time_limit(2.0, "200 000 tareas, 100 000 de ellas listas desde el inicio"):
            order = self.m.find_order(n, pairs)
        self.validate(n, pairs, order)
        # etapa 5: el mismo DAG grande con una arista de vuelta que crea un ciclo muy largo
        pairs = shuffled_edges(rng, 100_000, 200_000, perm)
        pairs.extend([[perm[i + 1], perm[i]] for i in range(99_999)])  # cadena completa en el orden de perm
        pairs.append([perm[0], perm[-1]])  # el último antes que el primero: ciclo de 100 000 tareas
        with self.time_limit(2.5, "ciclo de 100 000 tareas dentro de un grafo de 100 000 nodos"):
            order = self.m.find_order(100_000, pairs)
        self.expect(order, [], num_courses=100_000, prerequisites="DAG grande + ciclo gigante")
