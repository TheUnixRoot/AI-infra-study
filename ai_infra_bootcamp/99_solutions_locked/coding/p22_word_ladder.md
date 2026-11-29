# p22 · Word Ladder (BFS)

## Hint 1
Piensa en las palabras como nodos de un grafo donde dos palabras están unidas si se diferencian en una sola letra. ¿Qué algoritmo
encuentra el camino con **menos aristas** en un grafo sin pesos? Y, para construir las vecinas de una palabra sin comparar con todas
las demás, ¿qué tienen en común `hot`, `hit` y `hat`?

## Hint 2
**BFS** desde `begin_word`, contando palabras (empieza en 1). Para encontrar vecinas en O(L) por palabra: agrupa el diccionario en **cubos por patrón**
(`hot` → `*ot`, `h*t`, `ho*`): dos palabras son vecinas si comparten algún patrón. Al expandir una palabra, genera sus L patrones y recorre sus cubos.
Marca las palabras vistas, y descarta (o vacía) un cubo cuando ya lo has expandido para no recorrerlo otra vez. Si `end_word` no está en la lista, la respuesta es 0 sin buscar.

## Solución
BFS por niveles sobre el grafo implícito de palabras. Preproceso: para cada palabra, L patrones con un comodín → **O(N · L²)** (construir cada patrón cuesta O(L)).
Búsqueda: cada palabra entra una vez en la cola y genera L patrones; cada cubo se recorre una sola vez (se elimina tras expandirlo), así que el coste total
sigue siendo **O(N · L²)**, con memoria **O(N · L)**. El BFS garantiza que la primera vez que se alcanza `end_word` es por el camino más corto; la respuesta
es el número de palabras de la secuencia (aristas + 1).

Errores típicos:
- Comparar cada palabra con todas las demás para ver si son vecinas: O(N² · L); con 10 000 palabras tarda decenas de segundos.
- Probar las 26 letras en cada posición (O(26 · N · L²)) es una alternativa válida, pero con alfabetos grandes o palabras largas es más lenta que los cubos.
- Devolver el número de transformaciones (aristas) en lugar del de palabras (off by one), o no contar `begin_word`.
- Olvidar que `end_word` debe estar en la lista (y que `begin_word` no tiene por qué estarlo); olvidar el conjunto `seen` y entrar en bucles.
- DFS en lugar de BFS: encuentra *un* camino, no el más corto, y puede ser exponencial.
- Modificar `word_list` (p. ej. `word_list.remove(...)` al visitar): además de mutar la entrada, es O(N) por operación.

Variantes de entrevista: "Word Ladder II" (devolver **todos** los caminos más cortos: BFS guardando padres y reconstrucción con DFS);
"BFS bidireccional" (expande desde ambos extremos; reduce mucho el espacio explorado con diccionarios densos);
"¿y si las palabras tienen distinta longitud o se permiten inserciones y borrados?" (distancia de edición como vecindad);
"¿y si el diccionario no cabe en memoria?" (índice de cubos en disco / base de datos clave-valor).
