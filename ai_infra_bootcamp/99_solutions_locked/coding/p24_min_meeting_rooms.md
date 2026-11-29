# p24 · Meeting Rooms II (mínimo de salas / GPUs)

## Hint 1
El número de GPUs que necesitas es el número máximo de reservas activas **a la vez**. Si recorres las reservas en orden de inicio,
cuando llega una nueva, ¿qué te basta saber de las que ya están en curso para decidir si puede reutilizar una GPU?

## Hint 2
Ordena (una copia) por `start` y mantén un **min-heap con los `end`** de las reservas en curso: la cima es la GPU que antes queda libre.
Para cada reserva: si `heap[0] <= start`, esa GPU ya está libre (semiabierto: `end == start` vale) → sustituye su fin por el nuevo
(`heapreplace`); si no, hace falta una GPU más (`heappush`). La respuesta es el tamaño final del heap.
Alternativa equivalente: dos listas ordenadas (inicios y fines) y dos punteros, o un barrido de eventos `(t, +1/-1)` procesando los `-1` antes que los `+1` en empate.

## Solución
Barrido por inicio + min-heap de fines. Invariante: tras procesar una reserva, el heap contiene un fin por GPU asignada y su cima es la GPU que
antes se libera; como solo se reutiliza cuando la cima ya está libre, nunca hay dos reservas activas en la misma GPU, y solo se añade una GPU cuando
**todas** están ocupadas en `start` (hay `len(heap) + 1` reservas activas simultáneamente), así que el tamaño final es exactamente el pico.
Tiempo **O(n log n)** (ordenar + n operaciones de heap), memoria **O(n)**.

Errores típicos:
- Usar `<` en lugar de `<=` al comparar con la cima: `[1, 5]` y `[5, 8]` pedirían 2 GPUs (el enunciado dice que se reutiliza).
- Barrido de eventos con el desempate al revés (`+1` antes que `-1` en el mismo instante): mismo fallo.
- `bookings.sort()`: muta la entrada.
- Comparar solo con la reserva anterior (no con todas las activas): falla con `[[1, 100], [2, 3], [4, 5], [2, 50]]`.
- Un array de contadores indexado por tiempo: con tiempos hasta `10^9` (y negativos) no cabe en memoria.

Variantes de entrevista: devolver **qué GPU** recibe cada reserva (guarda `(end, gpu_id)` en el heap); *Meeting Rooms I* (¿basta 1?, ordenar y comparar vecinos);
reservas que piden `k` GPUs (barrido de eventos con `+k/-k`); reservas que llegan en streaming en orden de inicio (el mismo heap, online);
"¿cuántas reservas puedo aceptar con G GPUs?" (greedy por fin más temprano, intervalo-scheduling).
