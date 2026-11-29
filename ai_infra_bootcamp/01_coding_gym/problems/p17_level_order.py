"""p17 · Binary Tree Level Order Traversal

## Enunciado
Dada la raíz `root` de un árbol binario, devuelve su **recorrido por niveles** (BFS): una lista de listas con los
valores de cada nivel, **de arriba abajo** y, dentro de cada nivel, **de izquierda a derecha**.
Un árbol vacío (`root is None`) devuelve `[]`. No modifiques el árbol.

La clase `TreeNode` ya está definida abajo: forma parte del enunciado, no la cambies.

## Ejemplos
```
        3
       / \\
      9   20          level_order(root) → [[3], [9, 20], [15, 7]]
          / \\
         15  7
```
- `level_order(TreeNode(1))` → `[[1]]`
- `level_order(None)` → `[]`
- `level_order(TreeNode(1, None, TreeNode(2, None, TreeNode(3))))` → `[[1], [2], [3]]` (árbol que solo crece a la derecha)

## Restricciones
- `0 <= nº de nodos <= 200_000`; los valores son enteros cualesquiera (pueden repetirse y ser negativos).
- El árbol puede estar muy desbalanceado (hasta `10_000` niveles de profundidad): evita la recursión profunda.

## Complejidad esperada
Tiempo **O(n)**, memoria **O(w)** con `w` = anchura máxima del árbol (el tamaño de la cola). Sacar elementos del principio de
una `list` (`pop(0)`) es O(n) por operación y hace cuadrático el recorrido: falla el test de rendimiento.
"""
from __future__ import annotations


class TreeNode:
    def __init__(self, val: int = 0, left: TreeNode | None = None, right: TreeNode | None = None) -> None:
        self.val = val
        self.left = left
        self.right = right


def level_order(root: TreeNode | None) -> list[list[int]]:
    raise NotImplementedError
