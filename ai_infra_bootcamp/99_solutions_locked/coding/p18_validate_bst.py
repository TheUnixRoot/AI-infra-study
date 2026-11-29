"""p18 · Validate Binary Search Tree — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations


class TreeNode:
    """Nodo de un árbol binario (dato del enunciado)."""

    def __init__(self, val: int = 0, left: TreeNode | None = None, right: TreeNode | None = None) -> None:
        self.val = val
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        return f"TreeNode({self.val})"


def is_valid_bst(root: TreeNode | None) -> bool:
    # Recorrido inorden ITERATIVO: en un BST válido las claves salen estrictamente crecientes.
    stack: list[TreeNode] = []
    prev: int | None = None  # None = aún no hemos visitado ningún nodo (no vale un centinela numérico)
    node = root
    while stack or node is not None:
        while node is not None:  # baja por la izquierda apilando
            stack.append(node)
            node = node.left
        node = stack.pop()
        if prev is not None and node.val <= prev:  # <= : las claves repetidas también son inválidas
            return False
        prev = node.val
        node = node.right
    return True
