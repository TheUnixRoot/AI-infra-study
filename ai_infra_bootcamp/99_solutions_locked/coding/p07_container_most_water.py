"""p07 · Container With Most Water — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations


def max_area(height: list[int]) -> int:
    lo, hi = 0, len(height) - 1
    best = 0
    while lo < hi:
        h = min(height[lo], height[hi])
        best = max(best, h * (hi - lo))
        # La altura la limita la línea más baja: moverla es la única opción que puede mejorar
        # (mover la alta solo reduce el ancho sin poder subir la altura).
        if height[lo] < height[hi]:
            lo += 1
        else:
            hi -= 1
    return best
