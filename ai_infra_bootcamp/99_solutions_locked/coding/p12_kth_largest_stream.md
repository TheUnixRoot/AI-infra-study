# p12 · Kth Largest Element in a Stream

## Hint 1
Ordenar todo el flujo en cada `add` funciona pero es lento. Para responder "¿cuál es el k-ésimo mayor?" solo
importan los **k mayores** vistos hasta ahora; el resto jamás podrá ser la respuesta. ¿Cuál de esos k es el que te piden?

## Hint 2
Mantén un **min-heap de tamaño k** (`heapq`) con los k mayores. Su raíz es el más pequeño de los k mayores, es decir,
el k-ésimo mayor. En `add(val)`: si aún no hay k elementos, haz `heappush`; si no, y `val` es mayor que la raíz,
sustituye la raíz por `val` (`heapreplace`); si no, `val` no entra. Devuelve siempre la raíz.

## Solución
Min-heap acotado a k elementos. Invariante: el heap contiene exactamente los k mayores del flujo y su raíz es el menor
de ellos, o sea el k-ésimo mayor. Cada `add` cuesta **O(log k)** (un `heapreplace`/`heappush`) y consultar la respuesta
es O(1); la memoria es **O(k)**. La inicialización con `heapify` + recortar a k cuesta O(n + (n-k) log n).

Errores típicos:
- Usar un max-heap con todo el flujo: cada consulta necesita extraer k-1 elementos (O(k log n)).
- Hacer `sorted(...)` o `insort` en cada `add`: O(n log n) u O(n) por inserción.
- Olvidar recortar el heap a k elementos en el constructor (la raíz sería el mínimo global, no el k-ésimo mayor).
- Descartar duplicados (usar un `set`): el k-ésimo mayor cuenta las repeticiones.
- Mutar la lista `nums` del llamador al hacer `heapify` directamente sobre ella.

Variantes de entrevista: "¿y si `k` cambia con el tiempo?", "¿y si el flujo es infinito?" (con el heap acotado la memoria
sigue siendo O(k)), "mediana de un flujo" (p13, dos heaps) y "top-K frecuentes" (p03).
