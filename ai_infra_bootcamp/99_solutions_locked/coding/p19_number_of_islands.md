# p19 · Number of Islands

## Hint 1
Cada isla es un grupo de celdas `"1"` alcanzables unas desde otras. Si encuentras una celda de tierra que **todavía no has visto**,
¿qué puedes hacer para asegurarte de que no vuelves a contar ninguna de las celdas de esa misma isla?

## Hint 2
Recorre todas las celdas; cuando halles un `"1"` no visitado, suma 1 e **inunda** su isla entera con un DFS/BFS desde ahí,
marcando cada celda como visitada. Hazlo con una **pila o `deque` explícita** (una isla puede tener ~500 000 celdas: la recursión revienta)
y con una matriz `visited` propia (no modifiques `grid`). Marca la celda **al apilarla**, no al desapilarla. Los vecinos son solo los 4 ortogonales,
y los índices negativos de Python no deben "envolver" el mapa.

## Solución
Barrido de todas las celdas + inundación iterativa. Cada celda se visita una vez en el barrido y se apila a lo sumo una vez
(porque se marca como vista al apilar), así que el coste total es **O(filas · columnas)** en tiempo y **O(filas · columnas)** en memoria
(`visited` + la pila en el peor caso). El contador de islas es el número de veces que el barrido encuentra una celda de tierra no visitada.

Errores típicos:
- DFS recursivo: `RecursionError` con una isla en forma de serpiente (profundidad ~500 000). Subir `sys.setrecursionlimit` no es una solución fiable.
- Comprobar solo `r < rows` y `c < cols` y olvidar `r >= 0`/`c >= 0`: en Python `grid[-1]` es la última fila, así que el mapa "se envuelve" y se unen islas lejanas.
- Marcar al desapilar en vez de al apilar: la misma celda entra muchas veces en la pila (coste mucho mayor).
- `visited` como lista o `list.pop(0)` como cola: O(n) por operación; usa `set`/matriz booleana y `deque.popleft()`.
- Copiar el mapa (o recrear `visited`) por cada isla: O(islas · celdas); con 500 000 islas no termina nunca.
- Modificar `grid` (convertir `"1"` en `"0"`) cuando el enunciado pide no hacerlo.

Variantes de entrevista: contar islas con conectividad de 8 vecinos; "¿y si el mapa llega como un stream de filas?" (union-find incremental por filas);
área de la isla más grande; islas distintas por forma; "Number of Islands II" (celdas que se van añadiendo: union-find con contador).
