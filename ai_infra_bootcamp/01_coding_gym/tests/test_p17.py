import random
from collections import deque

from _gym import GymTestCase, keep_shallow


def levels_by_dfs(root):
    """Referencia independiente de BFS: preorden iterativo (izquierda antes que derecha) guardando la profundidad."""
    levels = []
    stack = [(root, 0)] if root is not None else []
    while stack:
        node, depth = stack.pop()
        if depth == len(levels):
            levels.append([])
        levels[depth].append(node.val)
        if node.right is not None:
            stack.append((node.right, depth + 1))
        if node.left is not None:
            stack.append((node.left, depth + 1))
    return levels


def serialize(root):
    """Árbol -> lista por niveles con None (formato de build_tree), sin recursión; sirve para comparar estructuras."""
    out, queue = [], deque([root])
    while queue:
        node = queue.popleft()
        if node is None:
            out.append(None)
            continue
        out.append(node.val)
        queue.append(node.left)
        queue.append(node.right)
    while out and out[-1] is None:
        out.pop()
    return out


class TestLevelOrder(GymTestCase):
    PROBLEM = "p17_level_order"

    def setUp(self):
        keep_shallow(self, self.m.TreeNode, "left", "right")  # árboles de 10⁴–5·10⁴ niveles: ver _gym.keep_shallow

    def build_tree(self, values):
        """Construye el árbol a partir de la lista por niveles con None (formato de LeetCode): [3, 9, 20, None, None, 15, 7]."""
        if not values or values[0] is None:
            return None
        node_cls = self.m.TreeNode
        root = node_cls(values[0])
        queue, i = deque([root]), 1
        while queue and i < len(values):
            node = queue.popleft()
            if i < len(values) and values[i] is not None:
                node.left = node_cls(values[i])
                queue.append(node.left)
            i += 1
            if i < len(values) and values[i] is not None:
                node.right = node_cls(values[i])
                queue.append(node.right)
            i += 1
        return root

    def check(self, values, expected=None):
        """Construye el árbol `values`, llama a level_order y compara (con `expected` o con la referencia DFS)."""
        root = self.build_tree(values)
        res = self.m.level_order(root)
        self.assertIsInstance(res, list, "debes devolver una lista de listas")
        for level in res:
            self.assertIsInstance(level, list, "cada nivel debe ser una lista")
        self.expect(res, levels_by_dfs(root) if expected is None else expected, arbol=values)

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado."""
        self.check([3, 9, 20, None, None, 15, 7], [[3], [9, 20], [15, 7]])
        self.check([1], [[1]])
        self.check([], [])
        node = self.m.TreeNode
        self.expect(self.m.level_order(node(1, None, node(2, None, node(3)))), [[1], [2], [3]], arbol="1 -> der 2 -> der 3")
        self.expect(self.m.level_order(None), [], arbol=None)

    def test_02_arbol_vacio_y_un_nodo(self):
        """Árbol vacío (None) y árbol de un solo nodo."""
        self.expect(self.m.level_order(None), [], arbol=None)
        self.expect(self.m.level_order(self.m.TreeNode(7)), [[7]], arbol=[7])
        self.expect(self.m.level_order(self.m.TreeNode(0)), [[0]], arbol=[0])

    def test_03_arbol_perfecto(self):
        """Árbol perfecto de 3 niveles: cada nivel de izquierda a derecha."""
        self.check([1, 2, 3, 4, 5, 6, 7], [[1], [2, 3], [4, 5, 6, 7]])

    def test_04_solo_hijos_izquierdos_o_solo_derechos(self):
        """Árboles degenerados (listas enlazadas) hacia la izquierda y hacia la derecha."""
        self.check([1, 2, None, 3, None, 4], [[1], [2], [3], [4]])
        self.check([1, None, 2, None, 3, None, 4], [[1], [2], [3], [4]])

    def test_05_arbol_irregular_con_huecos(self):
        """Niveles con huecos: nodos sin hijo izquierdo o sin hijo derecho."""
        self.check([1, 2, 3, 4, None, None, 5], [[1], [2, 3], [4, 5]])
        self.check([1, 2, 3, None, 4, 5, None, None, 6], [[1], [2, 3], [4, 5], [6]])
        self.check([5, 4, 8, 11, None, 13, 4, 7, 2, None, None, 5, 1], [[5], [4, 8], [11, 13, 4], [7, 2, 5, 1]])

    def test_06_valores_negativos_cero_y_repetidos(self):
        """Valores negativos, cero y repetidos (se devuelven los valores, no se deduplican)."""
        self.check([0, -1, -1, None, 0, 0, None], [[0], [-1, -1], [0, 0]])
        self.check([2, 2, 2, 2, 2], [[2], [2, 2], [2, 2]])
        self.check([-10**9, 10**9, None, -10**9], [[-10**9], [10**9], [-10**9]])

    def test_07_no_modifica_el_arbol(self):
        """No debe alterar la estructura ni los valores del árbol."""
        values = [5, 4, 8, 11, None, 13, 4, 7, 2, None, None, 5, 1]
        root = self.build_tree(values)
        self.m.level_order(root)
        self.assertEqual(serialize(root), values, "level_order no debe modificar el árbol")

    def test_08_arbol_degenerado_muy_profundo(self):
        """Árbol en forma de lista enlazada de 10 000 niveles (no uses recursión profunda)."""
        n = 10_000
        right = [1]
        for v in range(2, n + 1):
            right += [None, v]  # cada nodo solo tiene hijo derecho
        left = [1]
        for v in range(2, n + 1):
            left += [v, None]  # cada nodo solo tiene hijo izquierdo
        zigzag = [1]
        for v in range(2, n + 1):
            zigzag += [v, None] if v % 2 == 0 else [None, v]  # alterna izquierda/derecha
        for values in (right, left, zigzag):
            root = self.build_tree(values)
            res = self.m.level_order(root)
            self.assertTrue(res == [[v] for v in range(1, n + 1)], f"árbol degenerado de {n} niveles: resultado incorrecto")

    def test_09_contra_referencia_dfs_arboles_aleatorios(self):
        """Cientos de árboles aleatorios (semilla fija) frente a una referencia basada en DFS."""
        rng = random.Random(1717)
        for _ in range(300):
            n = rng.randint(1, 40)
            node_cls = self.m.TreeNode
            root = node_cls(rng.randint(-9, 9))
            free = [(root, "left"), (root, "right")]  # huecos libres donde colgar nodos
            for _ in range(n - 1):
                parent, side = free.pop(rng.randrange(len(free)))
                child = node_cls(rng.randint(-9, 9))
                setattr(parent, side, child)
                free += [(child, "left"), (child, "right")]
            res = self.m.level_order(root)
            self.expect(res, levels_by_dfs(root), arbol=serialize(root))

    def test_99_rendimiento(self):
        """Árbol completo de 200 000 nodos: exige BFS O(n) (con list.pop(0) tarda segundos)."""
        n = 200_000
        root = self.build_tree(list(range(1, n + 1)))  # completo: el nodo con valor v tiene hijos 2v y 2v+1
        expected, depth = [], 0
        while (1 << depth) <= n:  # el nivel d contiene los valores 2^d .. 2^(d+1)-1 (hasta n)
            expected.append(list(range(1 << depth, min(1 << (depth + 1), n + 1))))
            depth += 1
        with self.time_limit(0.5, "level_order con 200 000 nodos"):
            res = self.m.level_order(root)
        self.assertEqual(len(res), len(expected), "número de niveles incorrecto en el árbol grande")
        self.assertTrue(res == expected, "algún nivel es incorrecto en el árbol grande")
