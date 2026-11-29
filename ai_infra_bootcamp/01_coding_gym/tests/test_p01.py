from _gym import GymTestCase


class TestTwoSum(GymTestCase):
    PROBLEM = "p01_two_sum"

    def check(self, nums, target):
        res = self.m.two_sum(list(nums), target)
        self.assertIsInstance(res, list, "debes devolver una lista [i, j]")
        self.assertEqual(len(res), 2, "debes devolver exactamente dos índices")
        i, j = res
        self.assertTrue(0 <= i < j < len(nums), f"índices inválidos o no ordenados: {res} (se pide i < j)")
        self.assertEqual(nums[i] + nums[j], target, f"nums[{i}] + nums[{j}] = {nums[i] + nums[j]} ≠ {target}")

    def test_01_ejemplos_del_enunciado(self):
        """Los tres ejemplos del enunciado."""
        self.expect(self.m.two_sum([2, 7, 11, 15], 9), [0, 1], nums=[2, 7, 11, 15], target=9)
        self.expect(self.m.two_sum([3, 2, 4], 6), [1, 2], nums=[3, 2, 4], target=6)
        self.expect(self.m.two_sum([3, 3], 6), [0, 1], nums=[3, 3], target=6)

    def test_02_negativos_y_cero(self):
        """Negativos, ceros y target 0."""
        self.check([-3, 4, 3, 90], 0)
        self.check([0, 4, 3, 0], 0)
        self.check([-10, -7, -2, 5], -12)

    def test_03_no_reutiliza_elemento(self):
        """No puede usar el mismo elemento dos veces (5+5 con un solo 5 no vale)."""
        self.check([5, 1, 5, 9], 10)
        self.check([1, 5, 9], 14)

    def test_04_no_modifica_la_entrada(self):
        """No debe mutar la lista de entrada."""
        data = [2, 7, 11, 15]
        self.m.two_sum(data, 9)
        self.assertEqual(data, [2, 7, 11, 15], "two_sum no debe modificar nums")

    def test_99_rendimiento(self):
        """n = 100 000 con la pareja al final: exige O(n)."""
        n = 100_000
        nums = list(range(1, n - 1)) + [10**9 - 1, 10**9]  # pareja única al final
        with self.time_limit(1.0, "two_sum con 100 000 elementos"):
            res = self.m.two_sum(nums, 2 * 10**9 - 1)
        self.assertEqual(sorted(res), [n - 2, n - 1])
