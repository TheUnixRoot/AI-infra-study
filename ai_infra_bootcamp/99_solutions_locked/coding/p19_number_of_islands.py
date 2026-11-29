"""p19 · Number of Islands — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations


def num_islands(grid: list[list[str]]) -> int:
    if not grid or not grid[0]:
        return 0
    rows, cols = len(grid), len(grid[0])
    seen = [[False] * cols for _ in range(rows)]  # no tocamos `grid`
    islands = 0
    for r0 in range(rows):
        for c0 in range(cols):
            if grid[r0][c0] != "1" or seen[r0][c0]:
                continue
            islands += 1  # primera celda que vemos de una isla nueva: la inundamos entera
            seen[r0][c0] = True
            stack = [(r0, c0)]  # DFS con pila explícita: sin recursión (una isla puede tener 500 000 celdas)
            while stack:
                r, c = stack.pop()
                for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                    # los índices negativos NO se envuelven: hay que comprobar los límites explícitamente
                    if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == "1" and not seen[nr][nc]:
                        seen[nr][nc] = True  # se marca al apilar (no al desapilar) para no apilar dos veces
                        stack.append((nr, nc))
    return islands
