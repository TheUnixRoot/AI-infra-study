import random
from collections import Counter

from _gym import GymTestCase

MAYUSCULAS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def brute(s, t):
    """Referencia cúbica y obviamente correcta: ventanas por longitud creciente y, a igual longitud, de izquierda a derecha."""
    if not t:
        return ""
    need = Counter(t)
    for largo in range(len(t), len(s) + 1):
        for ini in range(len(s) - largo + 1):
            ventana = Counter(s[ini:ini + largo])
            if all(ventana[c] >= k for c, k in need.items()):
                return s[ini:ini + largo]
    return ""


class TestMinWindow(GymTestCase):
    PROBLEM = "p09_min_window_substring"
    _lento = False  # lo activan los tests de rendimiento pequeños si fallan por tiempo, para no colgar los grandes

    def check(self, s, t, esperado=None):
        res = self.m.min_window(s, t)
        self.assertIsInstance(res, str, "debes devolver el string de la ventana, no sus índices")
        self.expect(res, brute(s, t) if esperado is None else esperado, s=s, t=t)

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado."""
        self.check("ADOBECODEBANC", "ABC", "BANC")
        self.check("a", "a", "a")
        self.check("a", "aa", "")
        self.check("abxba", "ab", "ab")

    def test_02_sin_ventana_valida(self):
        """Cuando s no contiene todos los caracteres de t (o no los suficientes) devuelve cadena vacía."""
        self.check("a", "b", "")
        self.check("abc", "d", "")
        self.check("ab", "abc", "")
        self.check("aab", "abb", "")
        self.check("abcdef", "faz", "")

    def test_03_vacios(self):
        """s vacío, t vacío o ambos: no hay ventana, devuelve cadena vacía."""
        self.check("", "a", "")
        self.check("abc", "", "")
        self.check("", "", "")

    def test_04_caracteres_repetidos_en_t(self):
        """Las repeticiones de t cuentan: la ventana necesita tantas copias de cada carácter."""
        self.check("aab", "aab", "aab")
        self.check("aa", "aa", "aa")
        self.check("aaflslflsldkalskaaa", "aaa", "aaa")
        self.check("ADOBECODEBANC", "AABC", "ADOBECODEBA")
        self.check("abaacbab", "aabc")
        self.check("bbaa", "aba", "baa")

    def test_05_empate_gana_la_mas_a_la_izquierda(self):
        """Con varias ventanas de longitud mínima, devuelve la que empieza antes."""
        self.check("abxba", "ab", "ab")
        self.check("baxab", "ab", "ba")
        self.check("xabyba", "ab", "ab")
        self.check("cabbcab", "abc", "cab")

    def test_06_ventana_en_los_bordes(self):
        """La ventana puede ser el principio, el final o toda la cadena."""
        self.check("abcxx", "ab", "ab")
        self.check("xxabc", "bc", "bc")
        self.check("abc", "abc", "abc")
        self.check("xaxxxbx", "ab", "axxxb")

    def test_07_mayusculas_y_minusculas(self):
        """Mayúsculas y minúsculas son caracteres distintos."""
        self.check("aA", "Aa", "aA")
        self.check("abcABC", "Ab", "bcA")
        self.check("abc", "ABC", "")

    def test_08_contra_fuerza_bruta(self):
        """500 entradas pseudoaleatorias (semilla fija, alfabeto pequeño, t con repetidos) contra la versión cúbica."""
        rng = random.Random(909)
        for _ in range(500):
            s = "".join(rng.choice("abc") for _ in range(rng.randint(0, 14)))
            t = "".join(rng.choice("abc") for _ in range(rng.randint(0, 4)))
            self.check(s, t)

    def test_96_rendimiento_cubico(self):
        """~400 caracteres: mirar cada ventana con un contador nuevo (O(n³)) no termina a tiempo."""
        s, t = "ab" * 200 + "c", "abc"
        try:
            with self.time_limit(0.1, "min_window con 401 caracteres"):
                res = self.m.min_window(s, t)
        except AssertionError:
            type(self)._lento = True
            raise
        self.expect(res, "abc", n=len(s))

    def test_97_rendimiento_cuadratico(self):
        """~8 000 caracteres con la única «c» al final: reiniciar la ventana desde cada posición (O(n²)) no termina a tiempo."""
        if type(self)._lento:
            self.fail("No se ejecuta con 8 000 caracteres: tu solución ya falló el test de 401 por tiempo.")
        s, t = "ab" * 4_000 + "c", "abc"
        try:
            with self.time_limit(0.1, "min_window con 8 001 caracteres"):
                res = self.m.min_window(s, t)
        except AssertionError:
            type(self)._lento = True
            raise
        self.expect(res, "abc", n=len(s))

    def test_99_rendimiento(self):
        """~200 000 caracteres con una ventana mínima escondida: exige una sola pasada."""
        if type(self)._lento:
            self.fail("No se ejecuta con 200 000 caracteres: tu solución ya falló un test de rendimiento anterior.")
        rng = random.Random(99)
        n = 200_000
        # Relleno en minúsculas (nada de t). Grupo 1: las 26 mayúsculas dispersas. Grupo 2: las 26 mayúsculas juntas.
        s = [rng.choice("abcdefghij") for _ in range(n)]
        sitios = rng.sample(range(n), 26)
        for pos, letra in zip(sitios, MAYUSCULAS):
            s[pos] = letra
        bloque = list(MAYUSCULAS)
        rng.shuffle(bloque)
        inicio = 123_457
        s[inicio:inicio + 26] = bloque
        texto = "".join(s)
        t = list(MAYUSCULAS)
        rng.shuffle(t)
        t = "".join(t)
        with self.time_limit(1.5, "min_window con 200 000 caracteres (26 letras en juego)"):
            res = self.m.min_window(texto, t)
        self.expect(res, "".join(bloque), n=n)
        # Caso largo sin ventana: t pide una letra que no está en s.
        with self.time_limit(1.0, "min_window con 200 000 caracteres (sin ventana)"):
            res = self.m.min_window("ab" * 100_000, "abz")
        self.expect(res, "", caso="sin ventana")
