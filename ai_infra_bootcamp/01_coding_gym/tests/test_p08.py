import random

from _gym import GymTestCase


def brute(s):
    """Referencia cuadrática obviamente correcta: desde cada inicio, extiende hasta el primer repetido."""
    best = 0
    for i in range(len(s)):
        seen = set()
        for ch in s[i:]:
            if ch in seen:
                break
            seen.add(ch)
        best = max(best, len(seen))
    return best


def distintos(n):
    """n caracteres CJK todos diferentes (puntos de código 0x20000 + i)."""
    return "".join(chr(0x20000 + i) for i in range(n))


class TestLongestSubstring(GymTestCase):
    PROBLEM = "p08_longest_substring_no_repeat"
    _lento = False  # lo activa test_97 si falla por tiempo, para no colgar test_99 con una solución O(n²)

    def check(self, s, esperado=None):
        res = self.m.length_of_longest_substring(s)
        self.assertIsInstance(res, int, "debes devolver la longitud (un entero), no la subcadena")
        self.expect(res, brute(s) if esperado is None else esperado, s=s)

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado."""
        self.check("abcabcbb", 3)
        self.check("bbbbb", 1)
        self.check("pwwkew", 3)
        self.check("", 0)

    def test_02_vacio_y_un_caracter(self):
        """Cadena vacía y cadenas de un solo carácter (también un espacio)."""
        self.check("", 0)
        self.check("a", 1)
        self.check(" ", 1)

    def test_03_todos_distintos_o_todos_iguales(self):
        """Todo distinto (devuelve len(s)) y todo igual (devuelve 1)."""
        self.check("abcdef", 6)
        self.check("abcdefghijklmnopqrstuvwxyz", 26)
        self.check("aaaa", 1)
        self.check("   ", 1)

    def test_04_repetido_fuera_de_la_ventana(self):
        """Un repetido que ya salió de la ventana no debe mover el inicio hacia atrás."""
        self.check("abba", 2)
        self.check("tmmzuxt", 5)
        self.check("dvdf", 3)
        self.check("anviaj", 5)
        self.check("abcbda", 4)

    def test_05_ventana_en_medio_o_al_final(self):
        """La mejor ventana puede estar al principio, en el medio o al final."""
        self.check("abcaabcdef", 6)
        self.check("aabcdeaa", 5)
        self.check("aaaabcd", 4)
        self.check("xxabcdefg", 8)

    def test_06_mayusculas_digitos_simbolos_y_unicode(self):
        """Distingue mayúsculas de minúsculas; admite dígitos, símbolos, espacios y Unicode."""
        self.check("aA", 2)
        self.check("aAbBaA", 4)
        self.check("a b a", 3)
        self.check("!@#!@#", 3)
        self.check("1231 2", 4)
        self.check("日本語日本", 3)
        self.check("ñandú ñ", 6)

    def test_07_contra_fuerza_bruta(self):
        """500 cadenas pseudoaleatorias (semilla fija, alfabeto pequeño) contra la versión cuadrática."""
        rng = random.Random(808)
        for _ in range(500):
            s = "".join(rng.choice("abcd") for _ in range(rng.randint(0, 14)))
            self.check(s)

    def test_97_rendimiento_cuadratico(self):
        """5 000 caracteres todos distintos: reiniciar el recuento desde cada posición (O(n²)) no termina a tiempo."""
        n = 5_000
        s = distintos(n)
        try:
            with self.time_limit(0.05, "length_of_longest_substring con 5 000 caracteres distintos"):
                res = self.m.length_of_longest_substring(s)
        except AssertionError:
            type(self)._lento = True
            raise
        self.expect(res, n, n=n)

    def test_98_rendimiento_ventana_enorme(self):
        """100 000 caracteres todos distintos: re-escanear la ventana en cada paso, aunque sea con `in`, es O(n²)."""
        if type(self)._lento:
            self.fail("No se ejecuta con 100 000 caracteres: tu solución ya falló el test de 5 000 por tiempo.")
        n = 100_000
        s = distintos(n)
        try:
            with self.time_limit(0.5, "length_of_longest_substring con 100 000 caracteres distintos"):
                res = self.m.length_of_longest_substring(s)
        except AssertionError:
            type(self)._lento = True
            raise
        self.expect(res, n, n=n)

    def test_99_rendimiento(self):
        """200 000 caracteres (periódico, alterno y constante): exige una sola pasada."""
        if type(self)._lento:
            self.fail("No se ejecuta con 200 000 caracteres: tu solución ya falló un test de rendimiento anterior.")
        casos = [
            ("periodo de 1000 caracteres distintos", distintos(1_000) * 200, 1_000),
            ("«ab» repetido", "ab" * 100_000, 2),
            ("un solo carácter repetido", "z" * 200_000, 1),
        ]
        for nombre, s, esperado in casos:
            with self.time_limit(0.8, f"length_of_longest_substring con 200 000 caracteres ({nombre})"):
                res = self.m.length_of_longest_substring(s)
            self.expect(res, esperado, caso=nombre)
