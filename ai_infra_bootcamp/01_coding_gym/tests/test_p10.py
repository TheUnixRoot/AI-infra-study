import random

from _gym import GymTestCase

OPEN = "([{"
CLOSE = {"(": ")", "[": "]", "{": "}"}


def brute_force(s):
    """Referencia lenta pero obviamente correcta: elimina pares adyacentes hasta que no quede ninguno."""
    prev = None
    while prev != s:
        prev = s
        s = s.replace("()", "").replace("[]", "").replace("{}", "")
    return s == ""


def random_valid(rng, pairs):
    """Cadena válida con `pairs` pares y tipos mezclados (construida con una pila explícita)."""
    out, stack, opened = [], [], 0
    while opened < pairs or stack:
        if opened < pairs and (not stack or rng.random() < 0.5):
            o = rng.choice(OPEN)
            out.append(o)
            stack.append(o)
            opened += 1
        else:
            out.append(CLOSE[stack.pop()])
    return "".join(out)


class TestValidParentheses(GymTestCase):
    PROBLEM = "p10_valid_parentheses"

    def check(self, s, expected):
        res = self.m.is_valid(s)
        self.assertIsInstance(res, bool, f"debes devolver un bool, no {type(res).__name__}")
        self.expect(res, expected, s=s)

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado."""
        for s, expected in [("()", True), ("()[]{}", True), ("{[]}", True), ("(]", False),
                            ("([)]", False), (")(", False), ("", True)]:
            self.check(s, expected)

    def test_02_validas_con_tipos_mezclados(self):
        """Cadenas válidas: anidadas, consecutivas y combinadas."""
        for s in ["{[()]}", "([]){}", "((()))", "[({})]", "()()()", "{}[]()", "([{}])[]{()}", "[[]]{{}}(())"]:
            self.check(s, True)

    def test_03_tipos_que_no_coinciden(self):
        """El cierre es de otro tipo que la apertura."""
        for s in ["(}", "[)", "{]", "((]", "([{}]})", "{[(])}", "()]", "([}"]:
            self.check(s, False)

    def test_04_cierre_sin_apertura(self):
        """Cierres que no tienen una apertura previa que los case."""
        for s in [")", "]", "}", "())", "()]", "][", "(()))(", "}{", "()}()", "[]]["]:
            self.check(s, False)

    def test_05_aperturas_sin_cerrar(self):
        """Quedan aperturas abiertas al final."""
        for s in ["(", "[[", "((()", "{[]", "()[({}", "{{{{", "([{"]:
            self.check(s, False)

    def test_06_vacia_y_un_solo_caracter(self):
        """Cadena vacía y cadenas de un carácter."""
        self.check("", True)
        for ch in "()[]{}":
            self.check(ch, False)

    def test_07_el_orden_importa_no_solo_los_conteos(self):
        """Mismos conteos de aperturas y cierres, pero en orden incorrecto."""
        for s in ["([)]", "{[}]", ")(", "}{", "][", "(][)", "{(})", ")()(", "([)()]"]:
            self.check(s, False)

    def test_08_longitud_impar(self):
        """Longitud impar: nunca puede ser válida."""
        for s in ["(()", "())", "[]{", "((()))(", "{[(])}}"]:
            self.check(s, False)

    def test_09_contra_fuerza_bruta_aleatorio(self):
        """Mil cadenas aleatorias (semilla fija) frente a una referencia lenta."""
        rng = random.Random(1234)
        trues = falses = 0
        for _ in range(1000):
            kind = rng.randrange(3)
            if kind == 0:  # totalmente aleatoria
                s = "".join(rng.choice("()[]{}") for _ in range(rng.randrange(0, 13)))
            elif kind == 1:  # válida
                s = random_valid(rng, rng.randrange(0, 8))
            else:  # válida con una mutación (cambiar, borrar o insertar un carácter)
                chars = list(random_valid(rng, rng.randrange(1, 8)))
                i = rng.randrange(len(chars))
                op = rng.randrange(3)
                if op == 0:
                    chars[i] = rng.choice("()[]{}")
                elif op == 1:
                    del chars[i]
                else:
                    chars.insert(i, rng.choice("()[]{}"))
                s = "".join(chars)
            expected = brute_force(s)
            trues += expected
            falses += not expected
            self.check(s, expected)
        self.assertTrue(trues > 100 and falses > 100, "el generador del test debería producir válidas e inválidas")

    def test_10_anidamiento_profundo_sin_recursion(self):
        """Anidamiento de 5 000 niveles: no uses recursión."""
        n = 5_000
        self.check("(" * n + ")" * n, True)
        self.check("[{(" * n + ")}]" * n, True)
        self.check("(" * n + "]" + ")" * (n - 1), False)
        self.check("(" * n + ")" * (n - 1), False)

    def test_99_rendimiento(self):
        """Anidamiento de 60 000 caracteres y cadenas de 500 000: exige O(n)."""
        n = 30_000  # un `replace` en bucle hace n pasadas de O(n): segundos
        s = "(" * n + ")" * n
        with self.time_limit(0.5, "is_valid con 30 000 niveles de anidamiento"):
            res = self.m.is_valid(s)
        self.assertIs(res, True, "una cadena válida de 60 000 caracteres debe devolver True")

        big = "([{" * 83_333 + "}])" * 83_333  # 499 998 caracteres, válida
        with self.time_limit(1.0, "is_valid con dos cadenas de 500 000 caracteres"):
            ok = self.m.is_valid(big)
            bad = self.m.is_valid(big + ")")
        self.assertIs(ok, True, "la cadena válida de 500 000 caracteres debe devolver True")
        self.assertIs(bad, False, "un cierre sobrante al final la invalida")
