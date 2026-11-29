import itertools
import random
from collections import deque

from _gym import GymTestCase


def brute_ladder(begin, end, words):
    """Oráculo independiente para listas pequeñas: BFS comparando todos los pares (O(N²·L))."""
    vocab = set(words)
    if end not in vocab:
        return 0
    nodes = list(vocab | {begin})

    def adjacent(a, b):
        return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1

    dist = {begin: 1}
    queue = deque([begin])
    while queue:
        cur = queue.popleft()
        for other in nodes:
            if other not in dist and adjacent(cur, other):
                dist[other] = dist[cur] + 1
                queue.append(other)
    return dist.get(end, 0)


class TestWordLadder(GymTestCase):
    PROBLEM = "p22_word_ladder"

    def check(self, begin, end, words, expected):
        snapshot = list(words)
        res = self.m.ladder_length(begin, end, words)
        if res != expected:
            self.fail(f"con begin={begin!r}, end={end!r}, word_list={snapshot}\n  esperado: {expected}\n  obtenido: {res}")

    def test_01_ejemplos_del_enunciado(self):
        """Los cuatro ejemplos del enunciado."""
        self.check("hit", "cog", ["hot", "dot", "dog", "lot", "log", "cog"], 5)
        self.check("hit", "cog", ["hot", "dot", "dog", "lot", "log"], 0)
        self.check("a", "c", ["a", "b", "c"], 2)
        self.check("hit", "hot", ["hot"], 2)

    def test_02_begin_word_puede_estar_en_la_lista(self):
        """Que begin_word esté (o no) en word_list no cambia el resultado."""
        self.check("hit", "cog", ["hit", "hot", "dot", "dog", "lot", "log", "cog"], 5)
        self.check("hit", "cog", ["cog", "hit", "log", "lot", "dog", "dot", "hot"], 5)

    def test_03_sin_camino_aunque_end_este_en_la_lista(self):
        """end_word está en la lista pero es inalcanzable: 0."""
        self.check("hit", "cog", ["hot", "dot", "cog"], 0)
        self.check("aaa", "zzz", ["aab", "abb", "bbb", "zzz"], 0)
        self.check("hit", "cog", ["cog"], 0)

    def test_04_lista_vacia_y_end_ausente(self):
        """Lista vacía o end_word ausente del diccionario: 0."""
        self.check("hit", "cog", [], 0)
        self.check("hit", "hot", ["dot", "dog"], 0)
        self.check("a", "b", [], 0)

    def test_05_devuelve_el_camino_mas_corto(self):
        """Con dos rutas posibles hay que devolver la más corta (y la larga si es la única)."""
        words = ["baa", "bba", "bbb", "aab", "acb", "ccb", "cbb"]
        self.check("aaa", "bbb", words, 4)  # aaa → baa → bba → bbb
        self.check("aaa", "bbb", [w for w in words if w != "baa"], 6)  # única ruta: aaa → aab → acb → ccb → cbb → bbb
        self.check("aaa", "bbb", [w for w in words if w != "bba"], 6)

    def test_06_palabras_repetidas(self):
        """Las palabras repetidas en la lista no alteran la respuesta."""
        self.check("hit", "cog", ["hot", "hot", "dot", "dot", "dog", "dog", "cog", "cog"], 5)
        self.check("hit", "hot", ["hot", "hot", "hot"], 2)

    def test_07_una_sola_letra(self):
        """Palabras de una letra: todas son vecinas entre sí."""
        self.check("a", "d", ["b", "c", "d"], 2)
        self.check("a", "d", ["b", "c"], 0)
        self.check("x", "y", ["y"], 2)

    def test_08_no_modifica_la_lista(self):
        """No debe modificar word_list (ni reordenarla ni borrar palabras)."""
        words = ["hot", "dot", "dog", "lot", "log", "cog"]
        snapshot = list(words)
        self.m.ladder_length("hit", "cog", words)
        self.assertEqual(words, snapshot, "ladder_length no debe modificar word_list (trabaja con una copia o un set)")

    def test_09_contra_oraculo_aleatorio(self):
        """Diccionarios aleatorios pequeños (semilla fija) comparados con un BFS por pares."""
        rng = random.Random(2209)
        distinct = set()
        for _ in range(400):
            length = rng.randint(1, 4)
            alphabet = "abc"[: rng.randint(2, 3)]
            space = ["".join(p) for p in itertools.product(alphabet, repeat=length)]
            if len(space) < 3:
                continue
            words = [rng.choice(space) for _ in range(rng.randint(0, 12))]
            begin, end = rng.sample(space, 2)
            expected = brute_ladder(begin, end, words)
            distinct.add(expected)
            self.check(begin, end, words, expected)
        self.assertGreaterEqual(len(distinct), 4)  # sanidad del propio test: hay respuestas muy variadas (0, 2, 3, ...)

    def test_99_rendimiento(self):
        """10 000 palabras de longitud 6: exige buckets de patrones (nada de comparar todos los pares)."""
        rng = random.Random(9922)
        space = ["".join(p) for p in itertools.product("abcde", repeat=6)]  # 15 625 palabras, grafo denso
        # etapa 1: 2 000 palabras, end_word aislado ("zzzzzz"): hay que explorar todo. O(N²) tarda varios segundos
        words = rng.sample(space, 2000) + ["zzzzzz"]
        with self.time_limit(0.6, "BFS sobre 2 000 palabras de longitud 6"):
            res = self.m.ladder_length("aaaaaa", "zzzzzz", words)
        self.expect(res, 0, begin="aaaaaa", end="zzzzzz", palabras="2000 aleatorias + zzzzzz")
        # etapa 2: tamaño máximo, end_word inalcanzable (exploración completa del componente)
        words = rng.sample(space, 9999) + ["zzzzzz"]
        with self.time_limit(3.0, "BFS sobre 10 000 palabras de longitud 6 (sin solución)"):
            res = self.m.ladder_length("aaaaaa", "zzzzzz", words)
        self.expect(res, 0, begin="aaaaaa", end="zzzzzz", palabras="9999 aleatorias + zzzzzz")
        # etapa 3: con solución. Cambiar 6 letras exige al menos 6 pasos, y la cadena eaaaaa → … → eeeeee existe
        chain = ["eaaaaa", "eeaaaa", "eeeaaa", "eeeeaa", "eeeeea", "eeeeee"]
        words = rng.sample(space, 9994) + chain
        rng.shuffle(words)
        with self.time_limit(3.0, "BFS sobre 10 000 palabras de longitud 6 (con solución)"):
            res = self.m.ladder_length("aaaaaa", "eeeeee", words)
        self.expect(res, 7, begin="aaaaaa", end="eeeeee", palabras="9994 aleatorias + una cadena de 6")
