import random

from _gym import GymTestCase


def norm(groups):
    """Forma normal para comparar: cada grupo ordenado y la lista de grupos ordenada."""
    return sorted(sorted(g) for g in groups)


def brute(strs):
    """Referencia cuadrática y obviamente correcta: compara cada palabra con el representante de cada grupo."""
    groups = []
    for w in strs:
        for g in groups:
            if sorted(g[0]) == sorted(w):
                g.append(w)
                break
        else:
            groups.append([w])
    return groups


class TestGroupAnagrams(GymTestCase):
    PROBLEM = "p02_group_anagrams"

    def check(self, strs):
        data = list(strs)
        res = self.m.group_anagrams(data)
        self.assertIsInstance(res, list, "debes devolver una lista de grupos")
        self.assertTrue(all(isinstance(g, list) for g in res), "cada grupo debe ser una lista de strings")
        self.expect(norm(res), norm(brute(strs)), strs=strs)

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado (sin importar el orden de grupos ni de palabras)."""
        self.check(["eat", "tea", "tan", "ate", "nat", "bat"])
        self.check([""])
        self.check(["a"])
        self.check(["ab", "ba", "ab"])

    def test_02_sin_anagramas(self):
        """Ninguna palabra es anagrama de otra: un grupo por palabra."""
        self.check(["abc", "def", "ghi"])
        self.check(["ab", "abc", "b", "a"])

    def test_03_lista_vacia_y_cadenas_vacias(self):
        """Lista vacía, cadenas vacías (juntas en un grupo) y palabras repetidas."""
        self.assertEqual(self.m.group_anagrams([]), [], "con strs vacío debes devolver []")
        self.check(["", "", "a", "a", "b"])
        self.check(["abc", "bca", "abc"])
        self.check(["", "a", ""])

    def test_04_letras_repetidas_y_longitudes(self):
        """Mismas letras pero distintas repeticiones o longitudes NO son anagramas."""
        self.check(["aab", "aba", "abb", "bba", "baa"])
        self.check(["aa", "a", "aaa", "a"])
        self.check(["ab", "a", "b", "ba"])

    def test_05_alfabeto_completo(self):
        """Palabras que usan las 26 letras, barajadas de formas distintas."""
        base = "abcdefghijklmnopqrstuvwxyz"
        rng = random.Random(5)
        words = []
        for _ in range(6):
            letters = list(base)
            rng.shuffle(letters)
            words.append("".join(letters))
        words += [base[:-1], base[1:], "z" * 26]
        self.check(words)

    def test_06_no_modifica_la_entrada(self):
        """No debe mutar la lista de entrada."""
        data = ["eat", "tea", "tan", "ate", "nat", "bat"]
        self.m.group_anagrams(data)
        self.assertEqual(data, ["eat", "tea", "tan", "ate", "nat", "bat"], "group_anagrams no debe modificar strs")

    def test_07_cada_palabra_una_vez(self):
        """Cada palabra de la entrada (con repeticiones) aparece exactamente una vez en la salida."""
        data = ["tab", "bat", "abt", "tab", "x", "x", "y", ""]
        res = self.m.group_anagrams(list(data))
        flat = sorted(w for g in res for w in g)
        self.expect(flat, sorted(data), strs=data)

    def test_08_contra_fuerza_bruta(self):
        """300 entradas pseudoaleatorias (semilla fija, alfabeto pequeño) contra una referencia cuadrática."""
        rng = random.Random(20240601)
        for _ in range(300):
            n = rng.randint(1, 25)
            strs = ["".join(rng.choice("abc") for _ in range(rng.randint(0, 4))) for _ in range(n)]
            self.check(strs)

    def test_99_rendimiento(self):
        """10 000 palabras en 5 000 grupos: exige agrupar con una firma, no comparar todas contra todas."""
        rng = random.Random(99)
        classes = {}
        words = []
        for _ in range(5_000):
            base = [rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(8, 15))]
            for _ in range(2):
                rng.shuffle(base)
                w = "".join(base)
                words.append(w)
                classes.setdefault("".join(sorted(w)), []).append(w)
        rng.shuffle(words)
        with self.time_limit(1.0, "group_anagrams con 10 000 palabras"):
            res = self.m.group_anagrams(words)
        self.assertEqual(len(res), len(classes), f"esperaba {len(classes)} grupos y obtuve {len(res)}")
        self.assertEqual(norm(res), norm(classes.values()), "los grupos no coinciden con los esperados")
