# p03 · Top K Frequent Elements

## Hint 1
Primero necesitas saber cuántas veces aparece cada valor. Después, el problema ya no va de `nums` sino de las frecuencias:
fíjate en que una frecuencia solo puede valer entre `1` y `len(nums)`. ¿Eso te permite evitar ordenar?

## Hint 2
Cuenta con un diccionario (`Counter`). Dos caminos: (a) un heap de tamaño `k` con las frecuencias (`heapq.nlargest(k, ...)` o un
min-heap que expulsa el menor cuando supera `k`): **O(n log k)**; (b) *bucket sort*: una lista donde el índice es la frecuencia y
cada celda guarda los valores con esa frecuencia; recórrela de la frecuencia mayor a la menor hasta juntar `k` valores: **O(n)**.

## Solución
`Counter(nums)` da `valor -> frecuencia` en O(n). Con buckets, `buckets[f]` es la lista de valores que aparecen `f` veces
(el máximo posible es `len(nums)`), y se recorre de `len(nums)` hacia abajo acumulando valores hasta llegar a `k`.
Tiempo **O(n)**, memoria **O(n)**. La alternativa con heap es **O(n log k)** en tiempo y **O(d + k)** de memoria extra, y es la
buena si `k` es pequeño o los datos llegan en streaming. Como el enunciado garantiza que no hay empate en el corte, el resultado es único.

Errores típicos: devolver las frecuencias en vez de los valores; contar con `nums.count(x)` para cada `x` (O(n·d));
ordenar todo con `sorted(counts, key=counts.get, reverse=True)[:k]` (correcto, pero O(d log d) y no es lo que piden);
dimensionar los buckets con `max(nums)` en vez de `len(nums)` (los valores pueden ser negativos o enormes: la frecuencia es el índice, no el valor);
mantener un heap de tamaño `d` (todos los distintos) en vez de `k`, con lo que pierdes la ventaja del heap acotado.

Variantes de entrevista: "¿y si los datos llegan en streaming y no caben en memoria?" (Count-Min Sketch + heap, o el algoritmo
Space-Saving / Misra-Gries para heavy hitters aproximados); "¿y si hay empates en el corte?" (hay que fijar un criterio de desempate).
