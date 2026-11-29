"""p17 · Binary Tree Level Order Traversal — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

from collections import deque


class TreeNode:
    def __init__(self, val: int = 0, left: TreeNode | None = None, right: TreeNode | None = None) -> None:
        self.val = val
        self.left = left
        self.right = right


def level_order(root: TreeNode | None) -> list[list[int]]:
    if root is None:
        return []
    levels: list[list[int]] = []
    queue = deque([root])  # deque: popleft() es O(1); list.pop(0) sería O(n)
    while queue:
        level = []
        for _ in range(len(queue)):  # len(queue) fija ahora cuántos nodos tiene ESTE nivel
            node = queue.popleft()
            level.append(node.val)
            if node.left is not None:
                queue.append(node.left)
            if node.right is not None:
                queue.append(node.right)
        levels.append(level)
    return levels
