# p33 · Merge de K streams de logs ordenados por timestamp

## Hint 1
En cada momento, el siguiente registro de la línea de tiempo global es el menor de los **K frentes** (el próximo registro de cada stream).
Solo necesitas tener en memoria esos K frentes. ¿Qué estructura te da el mínimo de K elementos y te deja sustituirlo por el siguiente de
su stream en menos de O(K)? ¿Y cómo consigues que no se lea nada hasta que alguien pida el primer registro?

## Hint 2
Un **min-heap** con tuplas `(clave, índice_de_stream, registro)`: el índice desempata (estabilidad por stream) y además impide que Python
llegue a comparar los registros. Escribe `merge_logs` como **generador** (`yield`): así ni siquiera `iter()` se ejecuta antes del primer `next()`.
Bucle: mira la cima, **emítela**, y solo después lee el siguiente registro de ese stream y haz `heapreplace` (o `heappop` si se agotó).
Para `check_sorted`, compara la clave nueva con la clave del registro que acabas de emitir de ese mismo stream.
Usa un centinela propio (`object()`) para "stream agotado": `None` puede ser un registro válido.

## Solución
K-way merge perezoso con heap de tamaño ≤ K. Invariante: el heap contiene exactamente un registro (el frente) de cada stream no agotado; como
cada stream está ordenado, el mínimo global es la cima. La tupla `(clave, i, registro)` ordena por clave y, en empate, por índice de stream; como `i`
es único en el heap, la comparación nunca llega al registro (no hay `TypeError` con dicts u objetos). Leer el siguiente registro **después** del `yield`
garantiza que para emitir `n` registros se leen como mucho `n + K`.
Tiempo **O(N log K)**, memoria **O(K)**. Funciona con streams infinitos.

Errores típicos:
- Meter en el heap `(clave, registro)` sin índice: en empate compara los registros (no estable y `TypeError` si no son comparables).
- Concatenar y ordenar (`sorted(chain(...))`): O(N) de memoria y se cuelga con streams infinitos.
- Buscar el mínimo recorriendo los K frentes en cada paso: O(N·K).
- Llamar a `iter()`/`next()` sobre los streams fuera del generador (en una función que devuelve el generador): rompe la pereza.
- Leer el siguiente registro **antes** del `yield`: lee de más (y con `tail -f` puede bloquearse esperando una línea que no hace falta todavía).
- Usar `None` como marca de fin, o capturar `StopIteration` de forma demasiado amplia y tragarse excepciones reales del stream.
- `heapq.merge(*streams, key=...)` resuelve el merge (es la respuesta de "en producción, usa la stdlib"), pero no hace `check_sorted`
  y la pregunta de entrevista es construir tú el merge.

Variantes de entrevista: K **ficheros** gigantes en disco (mismo algoritmo con lectores con buffer; es la fase de merge del *external sort*);
streams con **relojes desfasados** o desorden acotado (ventana de reordenación/watermark: buffer con heap y emitir solo lo que es más viejo que
`max_visto - delta`); merge distribuido (árbol de merges); deduplicar registros idénticos de réplicas en la mezcla; "¿y si un stream se bloquea?"
(con `asyncio`, merge de iteradores asíncronos con timeouts por stream).
