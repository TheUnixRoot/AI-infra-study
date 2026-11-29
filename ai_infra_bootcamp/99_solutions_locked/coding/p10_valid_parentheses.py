"""p10 · Valid Parentheses — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

_CLOSE_TO_OPEN = {")": "(", "]": "[", "}": "{"}


def is_valid(s: str) -> bool:
    stack: list[str] = []  # aperturas todavía sin cerrar, la última arriba
    for ch in s:
        opener = _CLOSE_TO_OPEN.get(ch)
        if opener is None:  # es una apertura
            stack.append(ch)
        elif not stack or stack.pop() != opener:  # cierre sin apertura, o de otro tipo
            return False
    return not stack  # sobran aperturas => inválida
