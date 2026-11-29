import math
import random

from _gym import GymTestCase


class _NoDiv(int):
    """Entero que rechaza la división (/, //, %, divmod, ** negativo): son los elementos del test «sin división»."""

    def _prohibido(self, *args, **kwargs):
        raise AssertionError("has usado división (/, //, %, divmod o una potencia negativa) y el enunciado la prohíbe")

    __truediv__ = __rtruediv__ = __floordiv__ = __rfloordiv__ = _prohibido
    __mod__ = __rmod__ = __divmod__ = __rdivmod__ = _prohibido

    def __pow__(self, exp, mod=None):
        if exp < 0:
            self._prohibido()
        return int.__pow__(self, exp, mod)


def brute(nums):
    """Referencia obvia y cuadrática: el producto de todo lo demás, calculado desde cero."""
    return [math.prod(nums[:i] + nums[i + 1:]) for i in range(len(nums))]


def small_nums(n, seed):
    """n valores en {-1, 1} con 20 dobles/menos dobles: |producto total| <= 2**20 (nada de enteros gigantes)."""
    rng = random.Random(seed)
    nums = [rng.choice((-1, 1)) for _ in range(n)]
    for i in rng.sample(range(n), 20):
        nums[i] *= 2
    return nums


def expected_without_zeros(nums):
    total = math.prod(nums)
    return [total // x for x in nums]  # exacto: cada x divide a total


class TestProductExceptSelf(GymTestCase):
    PROBLEM = "p04_product_except_self"
    _lento = False  # lo activa test_97 si falla por tiempo, para no colgar test_99 con una solución O(n²)

    def check(self, nums):
        res = self.m.product_except_self(list(nums))
        self.assertIsInstance(res, list, "debes devolver una lista")
        self.expect(res, brute(nums), nums=nums)

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado."""
        self.expect(self.m.product_except_self([1, 2, 3, 4]), [24, 12, 8, 6], nums=[1, 2, 3, 4])
        self.expect(self.m.product_except_self([-1, 1, 0, -3, 3]), [0, 0, 9, 0, 0], nums=[-1, 1, 0, -3, 3])
        self.expect(self.m.product_except_self([2, 3]), [3, 2], nums=[2, 3])

    def test_02_un_cero(self):
        """Un único cero: solo su posición es distinta de cero."""
        self.check([1, 2, 0, 4])
        self.check([0, 5, 6])
        self.check([7, 8, 0])
        self.check([0, 5])

    def test_03_varios_ceros(self):
        """Dos o más ceros: todo el resultado es cero."""
        self.expect(self.m.product_except_self([0, 3, 0]), [0, 0, 0], nums=[0, 3, 0])
        self.expect(self.m.product_except_self([0, 0]), [0, 0], nums=[0, 0])
        self.check([2, 0, 0, 5, 0])

    def test_04_negativos_y_unos(self):
        """Negativos (el signo se propaga) y arrays de unos."""
        self.expect(self.m.product_except_self([-1, 2, -3, 4]), [-24, 12, -8, 6], nums=[-1, 2, -3, 4])
        self.check([1, 1, 1])
        self.check([-2, -2])
        self.check([5, -5])

    def test_05_enteros_grandes(self):
        """Productos mayores que 64 bits (los enteros de Python no desbordan)."""
        nums = [10**9, 10**9, 10**9, -(10**9)]
        self.expect(self.m.product_except_self(list(nums)), [-(10**27), -(10**27), -(10**27), 10**27], nums=nums)

    def test_06_no_modifica_la_entrada(self):
        """No debe mutar la lista de entrada."""
        data = [1, 2, 3, 4]
        self.m.product_except_self(data)
        self.assertEqual(data, [1, 2, 3, 4], "product_except_self no debe modificar nums")

    def test_07_sin_division(self):
        """Los elementos rechazan la división: no puedes calcular «total / nums[i]»."""
        for vals in ([1, 2, 3, 4], [-1, 1, 0, -3, 3], [2, 3], [0, 0, 4]):
            data = [_NoDiv(v) for v in vals]
            self.expect(self.m.product_except_self(data), brute(vals), nums=vals)

    def test_08_contra_fuerza_bruta(self):
        """300 entradas pseudoaleatorias (semilla fija, con ceros y negativos) contra la versión cuadrática."""
        rng = random.Random(4242)
        for _ in range(300):
            nums = [rng.randint(-4, 4) for _ in range(rng.randint(2, 8))]
            self.check(nums)

    def test_97_rendimiento_cuadratico(self):
        """n = 8 000: una solución O(n²) no termina a tiempo."""
        nums = small_nums(8_000, 97)
        expected = expected_without_zeros(nums)
        data = list(nums)
        try:
            with self.time_limit(0.1, "product_except_self con 8 000 elementos"):
                res = self.m.product_except_self(data)
        except AssertionError:
            type(self)._lento = True
            raise
        self.expect(res, expected, nums=nums)

    def test_99_rendimiento(self):
        """n = 200 000 (sin ceros, con un cero y con varios): exige O(n)."""
        if type(self)._lento:
            self.fail("No se ejecuta con n = 200 000: tu solución ya falló el test de n = 8 000 por tiempo.")
        n = 200_000
        base = small_nums(n, 99)
        con_un_cero = list(base)
        con_un_cero[123_456] = 0
        esperado_un_cero = [0] * n
        esperado_un_cero[123_456] = math.prod(base[:123_456] + base[123_457:])
        con_varios_ceros = list(base)
        for i in (10, 77_777, 199_999):
            con_varios_ceros[i] = 0
        casos = [
            ("sin ceros", base, expected_without_zeros(base)),
            ("con un cero", con_un_cero, esperado_un_cero),
            ("con tres ceros", con_varios_ceros, [0] * n),
        ]
        for nombre, nums, esperado in casos:
            data = list(nums)
            with self.time_limit(1.0, f"product_except_self con 200 000 elementos ({nombre})"):
                res = self.m.product_except_self(data)
            self.expect(res, esperado, caso=nombre)
