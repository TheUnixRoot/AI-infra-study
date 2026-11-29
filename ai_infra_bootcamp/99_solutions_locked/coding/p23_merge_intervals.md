# p23 · Merge Intervals

## Hint 1
Si los intervalos estuvieran ordenados por su inicio, ¿contra cuántos intervalos tendrías que comparar el siguiente para saber si se solapa
con lo que llevas fusionado? ¿Qué tiene que cumplirse para que el siguiente intervalo "enlace" con el último fusionado?

## Hint 2
Ordena por `start` (copia: no reordenes la entrada) y recorre una sola vez manteniendo la lista `merged`. Para cada `[start, end]`:
si `start <= merged[-1][1]` (se solapa o se toca) extiende el último con `end = max(merged[-1][1], end)` (puede estar contenido y no alargarlo);
si no, añade un intervalo **nuevo** `[start, end]`. La comparación con el último basta porque, al estar ordenados por inicio, ningún intervalo anterior puede
llegar más lejos que el último fusionado.

## Solución
`sorted(intervals)` (O(n log n)) + una pasada lineal que extiende el último intervalo fusionado o abre uno nuevo. Invariante: `merged` es una lista ordenada de intervalos
disjuntos que cubre exactamente la unión de los intervalos procesados, y el inicio de cualquier intervalo pendiente es ≥ el de todos los de `merged`.
Tiempo **O(n log n)**, memoria **O(n)** (la lista de salida).

Errores típicos:
- Usar `<` en lugar de `<=`: no fusiona `[1, 4]` con `[4, 5]`, que el enunciado pide fusionar.
- Asignar `merged[-1][1] = end` en lugar de `max(...)`: rompe con `[[1, 10], [2, 3]]`.
- `intervals.sort()` y reutilizar las listas de la entrada (`merged.append(iv)` y luego editar `merged[-1][1]`): **muta la entrada** y comparte memoria con el resultado.
- Comparar cada intervalo con todos los ya fusionados, o fusionar repetidamente hasta alcanzar un punto fijo: O(n²) o peor.
- Olvidar la lista vacía (`intervals[0]` lanza `IndexError`).
- Ordenar solo por `end` (o sin ordenar): la comparación con el último deja de ser suficiente.

Variantes de entrevista: "Insert Interval" (insertar uno en una lista ya ordenada y fusionada en O(n), sin reordenar); "huecos libres" (el complemento de la unión);
"intersección de dos listas de intervalos ordenadas" (dos punteros); "stream de intervalos que llegan uno a uno" (estructura ordenada o árbol de intervalos);
"¿y si los intervalos son semiabiertos `[a, b)`?" (cambia `<=` por `<`).
