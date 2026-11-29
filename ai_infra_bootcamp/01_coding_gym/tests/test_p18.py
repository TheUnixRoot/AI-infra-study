import random
import sys
from collections import deque

from _gym import keep_shallow, GymTestCase, brief

DEEP = 50_000


def preorder_vals(root):
    """Claves en preorden (iterativo) para mostrar el árbol en los mensajes de fallo."""
    out, stack = [], [root]
    while stack:
        n = stack.pop()
        if n is not None:
            out.append(n.val)
            stack.append(n.right)
            stack.append(n.left)
    return out


def snapshot(root):
    """Identidad y claves de todos los nodos y enlaces: detecta cualquier mutación del árbol."""
    out, stack = [], [root]
    while stack:
        n = stack.pop()
        if n is not None:
            out.append((id(n), n.val, id(n.left), id(n.right)))
            stack.append(n.right)
            stack.append(n.left)
    return out


def subtree_vals(node):
    vals, stack = [], [node]
    while stack:
        n = stack.pop()
        if n is not None:
            vals.append(n.val)
            stack.append(n.left)
            stack.append(n.right)
    return vals


def brute_is_bst(root):
    """Definición literal: cada nodo > todo su subárbol izquierdo y < todo su subárbol derecho (O(n²))."""
    stack = [root]
    while stack:
        n = stack.pop()
        if n is None:
            continue
        if any(v >= n.val for v in subtree_vals(n.left)) or any(v <= n.val for v in subtree_vals(n.right)):
            return False
        stack.append(n.left)
        stack.append(n.right)
    return True


class TestValidateBst(GymTestCase):
    PROBLEM = "p18_validate_bst"

    def setUp(self):
        keep_shallow(self, self.m.TreeNode, "left", "right")  # árboles de 10⁴–5·10⁴ niveles: ver _gym.keep_shallow

    # ------------------------------------------------------------------ constructores de árboles
    def build(self, values):
        """Árbol por niveles estilo LeetCode (None = hijo ausente). Iterativo."""
        node_cls = self.m.TreeNode
        if not values or values[0] is None:
            return None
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

    def chain(self, vals, side="right"):
        """Cadena degenerada: cada nodo cuelga del anterior por `side`."""
        node_cls = self.m.TreeNode
        root = cur = node_cls(vals[0])
        for v in vals[1:]:
            nxt = node_cls(v)
            setattr(cur, side, nxt)
            cur = nxt
        return root, cur

    def zigzag(self, vals):
        """Cadena en zigzag: derecha, izquierda, derecha, ..."""
        node_cls = self.m.TreeNode
        root = cur = node_cls(vals[0])
        for i, v in enumerate(vals[1:]):
            nxt = node_cls(v)
            setattr(cur, "right" if i % 2 == 0 else "left", nxt)
            cur = nxt
        return root

    def balanced(self, n):
        """BST perfectamente equilibrado con claves 0..n-1 (iterativo)."""
        node_cls = self.m.TreeNode
        root = None
        stack = [(None, "", 0, n - 1)]
        while stack:
            parent, side, lo, hi = stack.pop()
            if lo > hi:
                continue
            mid = (lo + hi) // 2
            node = node_cls(mid)
            if parent is None:
                root = node
            else:
                setattr(parent, side, node)
            stack.append((node, "left", lo, mid - 1))
            stack.append((node, "right", mid + 1, hi))
        return root

    def check(self, values, expected):
        root = self.build(values)
        self.expect(self.m.is_valid_bst(root), expected, nivel_por_nivel=values)

    def call_deep(self, root):
        """Llama a la solución con un árbol profundo: mensaje claro ante RecursionError y vigila el límite."""
        limit = sys.getrecursionlimit()
        try:
            res = self.m.is_valid_bst(root)
        except RecursionError:
            self.fail(
                "RecursionError: el árbol tiene profundidad 50 000; "
                "usa una pila explícita (recorrido iterativo) en lugar de recursión"
            )
        finally:
            changed = sys.getrecursionlimit() != limit
            sys.setrecursionlimit(limit)
        if changed:
            self.fail("No subas sys.setrecursionlimit: resuelve el problema con una pila explícita (iterativo)")
        return res

    # ------------------------------------------------------------------ tests
    def test_01_ejemplos_del_enunciado(self):
        """Los cuatro ejemplos del enunciado."""
        node_cls = self.m.TreeNode
        self.assertIs(self.m.is_valid_bst(node_cls(2, node_cls(1), node_cls(3))), True)
        bad = node_cls(5, node_cls(1), node_cls(4, node_cls(3), node_cls(6)))
        self.expect(self.m.is_valid_bst(bad), False, arbol="[5, 1, 4, None, None, 3, 6]")
        self.expect(self.m.is_valid_bst(node_cls(1, node_cls(1))), False, arbol="[1, 1]")
        self.expect(self.m.is_valid_bst(None), True, arbol="None")

    def test_02_vacio_y_un_nodo(self):
        """Árbol vacío, un solo nodo y árboles de dos nodos."""
        self.check([], True)
        self.check([0], True)
        self.check([-7], True)
        self.check([2, 1], True)
        self.check([2, None, 3], True)
        self.check([2, 3], False)  # hijo izquierdo mayor que la raíz
        self.check([2, None, 1], False)  # hijo derecho menor que la raíz

    def test_03_claves_repetidas_invalidas(self):
        """Las claves iguales (en cualquier subárbol) invalidan el árbol."""
        self.check([2, 2, 2], False)
        self.check([1, None, 1], False)
        self.check([1, 1, None], False)
        self.check([2, 1, 3, None, 2], False)  # el hijo derecho del 1 repite la raíz (y es mayor que su padre)
        self.check([5, 3, 8, 1, 4, 7, 9], True)
        self.check([5, 3, 8, 1, 5, 7, 9], False)  # el hijo derecho del 3 repite la raíz

    def test_04_no_basta_comparar_con_el_padre(self):
        """La cota viene de todos los antecesores, no solo del padre."""
        self.check([5, 1, 4, None, None, 3, 6], False)
        self.check([10, 5, 15, None, None, 6, 20], False)  # 6 < 10 dentro del subárbol derecho
        self.check([10, 5, 15, 1, 12], False)  # 12 > 10 dentro del subárbol izquierdo
        self.check([3, 1, 5, 0, 2, 4, 6], True)
        self.check([3, 1, 5, 0, 4, 4, 6], False)
        self.check([8, 4, 12, 2, 6, 10, 14, 1, 3, 5, 9, 9, 11, 13, 15], False)  # el 9 cae en la rama del 6
        self.check([8, 4, 12, 2, 6, 10, 14, 1, 3, 5, 7, 9, 11, 13, 15], True)

    def test_05_valores_extremos(self):
        """Claves negativas y en los límites de 32 y 64 bits (cuidado con los centinelas)."""
        lo32, hi32 = -(2**31), 2**31 - 1
        lo64, hi64 = -(2**63), 2**63 - 1
        self.check([lo32], True)
        self.check([hi32], True)
        self.check([lo32, None, hi32], True)
        self.check([hi32, lo32], True)
        self.check([lo64, None, hi64], True)
        self.check([0, lo64, hi64], True)
        self.check([lo64, lo64], False)
        self.check([hi64, None, hi64], False)
        self.check([-1, -5, -3], False)
        self.check([-5, -10, -1], True)

    def test_06_no_modifica_el_arbol(self):
        """No debe modificar el árbol (ni claves ni enlaces)."""
        for values in ([5, 3, 8, 1, 4, 7, 9], [5, 1, 4, None, None, 3, 6]):
            root = self.build(values)
            before = snapshot(root)
            self.m.is_valid_bst(root)
            self.assertEqual(snapshot(root), before, "is_valid_bst no debe modificar el árbol")

    def test_07_contra_fuerza_bruta_aleatorio(self):
        """Árboles aleatorios (semilla fija) comparados con la definición literal de BST."""
        rng = random.Random(1806)
        results = {True: 0, False: 0}
        # (a) árboles arbitrarios por niveles con claves pequeñas (muchos repetidos y violaciones lejanas)
        for _ in range(250):
            n = rng.randint(1, 13)
            values = [rng.randint(0, 9) if i == 0 or rng.random() > 0.3 else None for i in range(n)]
            root = self.build(values)
            expected = brute_is_bst(root)
            results[expected] += 1
            self.expect(self.m.is_valid_bst(root), expected, nivel_por_nivel=values)
        # (b) BST construidos por inserción a los que a veces se les cambia una clave
        node_cls = self.m.TreeNode
        for _ in range(250):
            keys = rng.sample(range(100), rng.randint(1, 20))
            root = node_cls(keys[0])
            for k in keys[1:]:
                cur = root
                while True:
                    side = "left" if k < cur.val else "right"
                    nxt = getattr(cur, side)
                    if nxt is None:
                        setattr(cur, side, node_cls(k))
                        break
                    cur = nxt
            if rng.random() < 0.5:  # corromper una clave al azar
                nodes, stack = [], [root]
                while stack:
                    cur = stack.pop()
                    if cur is not None:
                        nodes.append(cur)
                        stack.extend((cur.left, cur.right))
                rng.choice(nodes).val = rng.randint(-5, 105)
            expected = brute_is_bst(root)
            results[expected] += 1
            self.expect(self.m.is_valid_bst(root), expected, preorden=brief(preorder_vals(root), 120))
        self.assertGreater(results[True], 40)  # sanidad del propio test: hay casos de ambos tipos
        self.assertGreater(results[False], 40)

    def test_08_cadenas_de_profundidad_50000(self):
        """Cadenas degeneradas de profundidad 50 000 (derecha, izquierda y zigzag): sin recursión."""
        asc = list(range(1, DEEP + 1))
        root, _ = self.chain(asc, "right")
        self.expect(self.call_deep(root), True, arbol="cadena derecha 1..50000")
        root, _ = self.chain(asc[::-1], "left")
        self.expect(self.call_deep(root), True, arbol="cadena izquierda 50000..1")
        lo, hi, vals = 0, DEEP + 1, []
        for i in range(DEEP):  # claves en zigzag que respetan las cotas de todos los antecesores
            if i % 2 == 0:
                lo += 1
                vals.append(lo)
            else:
                hi -= 1
                vals.append(hi)
        self.expect(self.call_deep(self.zigzag(vals)), True, arbol="cadena en zigzag válida de 50000 nodos")

    def test_09_violacion_solo_visible_en_un_antecesor_lejano(self):
        """Árbol de profundidad 50 000 cuyo único fallo choca con un antecesor remoto."""
        # cadena derecha 1..49999 y, al final, un hijo IZQUIERDO con clave 5: es menor que su padre (localmente ok),
        # pero al estar en el subárbol derecho de 1..49998 debería ser mayor que todos ellos: inválido.
        root, last = self.chain(list(range(1, DEEP)), "right")
        last.left = self.m.TreeNode(5)
        self.expect(self.call_deep(root), False, arbol="cadena derecha 1..49999 + hoja izquierda con clave 5")
        # cadena izquierda 50000..2 y un hijo derecho con clave grande: mayor que su padre, pero viola cotas lejanas
        root, last = self.chain(list(range(DEEP, 1, -1)), "left")
        last.right = self.m.TreeNode(DEEP - 10)
        self.expect(self.call_deep(root), False, arbol="cadena izquierda 50000..2 + hoja derecha con clave 49990")

    def test_99_rendimiento(self):
        """BST equilibrado de 65 535 nodos y cadena de 50 000: exige O(n) iterativo."""
        n = 2**16 - 1
        root = self.balanced(n)
        with self.time_limit(1.0, "BST equilibrado de 65 535 nodos"):
            res = self.call_deep(root)
        self.expect(res, True, arbol="BST equilibrado 0..65534")
        # intercambiamos las claves de la hoja más a la izquierda y la más a la derecha: ya no es un BST
        left_leaf = right_leaf = root
        while left_leaf.left is not None:
            left_leaf = left_leaf.left
        while right_leaf.right is not None:
            right_leaf = right_leaf.right
        left_leaf.val, right_leaf.val = right_leaf.val, left_leaf.val
        with self.time_limit(1.0, "BST equilibrado corrupto de 65 535 nodos"):
            res = self.call_deep(root)
        self.expect(res, False, arbol="BST equilibrado con dos hojas intercambiadas")
        root, _ = self.chain(list(range(1, DEEP + 1)), "right")
        with self.time_limit(1.0, "cadena derecha de 50 000 nodos"):
            res = self.call_deep(root)
        self.expect(res, True, arbol="cadena derecha 1..50000")
