# p01 · Two Sum

## Hint 1
Fuerza bruta: para cada `i`, busca `target - nums[i]` en el resto. ¿Qué estructura te permite preguntar
"¿he visto ya el valor X y en qué posición?" en O(1) medio?

## Hint 2
Recorre el array una sola vez guardando `valor -> índice` de lo ya visto. En cada `x`, antes de insertarlo,
mira si `target - x` ya está en el diccionario. Insertar **después** de consultar evita usar el mismo elemento dos veces.

## Solución
Hashmap de una pasada: `seen[x] = j` y consulta de `target - x`. Tiempo **O(n)**, memoria **O(n)**.

Errores típicos: insertar antes de consultar (empareja un elemento consigo mismo), devolver `[j, i]` en vez de `[i, j]`,
ordenar el array (pierdes los índices originales).
