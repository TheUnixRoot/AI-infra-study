# p15 · Koko Eating Bananas (búsqueda binaria sobre la respuesta)

## Hint 1
Fija una velocidad `k` y pregúntate: ¿cuántas horas tarda Koko con ella? Es fácil de calcular. Ahora piensa cómo cambia
ese número al subir `k`: ¿puede una velocidad mayor tardar **más**? ¿Qué te dice esa monotonía sobre el conjunto de
velocidades que "sirven"?

## Hint 2
Las velocidades válidas forman una "escalera": si `k` sirve, también sirve cualquier `k' > k`. Busca el primer `k` que
sirve con **búsqueda binaria sobre la respuesta** en el rango `[1, max(piles)]`. Para un `k` dado, las horas son
`sum(ceil(p / k) for p in piles)`; la condición es `horas <= h`. Si `mid` sirve, `hi = mid`; si no, `lo = mid + 1`.

## Solución
Búsqueda binaria sobre el espacio de respuestas con un predicado monótono ("con velocidad `k` llega a tiempo"):
`lo = 1`, `hi = max(piles)` (con esa velocidad cada montón tarda exactamente 1 hora y `len(piles) <= h`, así que siempre
sirve). Cada comprobación cuesta O(n) y hay O(log max(piles)) comprobaciones: **O(n log m)** tiempo, **O(1)** memoria.
El techo de la división se calcula con enteros, `(p + k - 1) // k`, para evitar errores de coma flotante con montones grandes.

Errores típicos:
- Probar `k = 1, 2, 3, ...` linealmente: O(n · respuesta); con montones de 10^9 no termina.
- Calcular el techo con `p / k` y `math.ceil` (precisión en floats) o con `p // k` a secas (olvida el resto).
- Bucle `while lo <= hi` con `hi = mid` (no termina) o devolver `hi`/`lo` equivocado: aquí se usa `while lo < hi` y se devuelve `lo`.
- Dejar `lo = 0` (división por cero) o `hi = sum(piles)` (válido pero malgasta iteraciones).
- Olvidar que cada hora solo se come de **un** montón (no se puede repartir una hora entre dos).

Variantes de entrevista: "Capacity To Ship Packages Within D Days" (LeetCode 1011), "Split Array Largest Sum" (LeetCode 410),
"Minimum Number of Days to Make m Bouquets" (LeetCode 1482): todas son "binary search on answer" con un predicado
monótono. Es el mismo patrón que buscar la capacidad mínima (réplicas, tokens/s) que cumple un SLO dado.
