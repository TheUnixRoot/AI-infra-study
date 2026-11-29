"""p18 · Validate Binary Search Tree

## Enunciado
Dado el nodo raíz `root` de un árbol binario (un `TreeNode`, o `None` si el árbol está vacío), devuelve `True`
si el árbol es un **árbol binario de búsqueda (BST) válido** y `False` en caso contrario.

Un BST válido cumple, para **cada** nodo:
- todas las claves de su subárbol izquierdo son **estrictamente menores** que la suya,
- todas las claves de su subárbol derecho son **estrictamente mayores** que la suya,
- y ambos subárboles son, a su vez, BST válidos.

Fíjate en que la condición afecta a **todo** el subárbol, no solo a los hijos directos: comparar cada nodo
únicamente con su padre no basta. Las claves repetidas hacen inválido el árbol. El árbol vacío es válido.
No modifiques el árbol. La clase `TreeNode` ya está definida más abajo: es un dato del enunciado, no la cambies.

## Ejemplos
- `is_valid_bst(TreeNode(2, TreeNode(1), TreeNode(3)))` → `True`
- `is_valid_bst(TreeNode(5, TreeNode(1), TreeNode(4, TreeNode(3), TreeNode(6))))` → `False`
  (el `3` cuelga a la derecha del `5` pero es menor que `5`)
- `is_valid_bst(TreeNode(1, TreeNode(1)))` → `False` (clave repetida)
- `is_valid_bst(None)` → `True`

## Restricciones
- De 0 a 100 000 nodos; claves enteras entre `-(2**63)` y `2**63 - 1` (los extremos son válidos).
- **El árbol puede tener profundidad 50 000** (p. ej. una cadena degenerada con cada nodo colgando del anterior).
  Una solución recursiva fallará con `RecursionError`: implementa un recorrido **iterativo** con pila explícita
  y no subas `sys.setrecursionlimit` (en el navegador la pila es todavía más pequeña).

## Complejidad esperada
Tiempo **O(n)**; memoria **O(h)** (h = altura del árbol; hasta O(n) en una cadena).
"""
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
    raise NotImplementedError
