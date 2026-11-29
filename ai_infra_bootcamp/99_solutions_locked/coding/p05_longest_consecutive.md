# p05 · Longest Consecutive Sequence

## Hint 1
Ordenar resuelve el problema en O(n log n), pero se pide O(n). Lo que necesitas para extender una secuencia es poder
preguntar "¿existe el valor `x + 1`?" en tiempo constante. Y piensa: si ya has contado la secuencia que empieza en `1`,
¿tiene sentido volver a contarla empezando en `2`, en `3`...?

## Hint 2
Mete todos los valores en un `set`. Solo arranca una cuenta en los valores que son el **inicio** de una secuencia, es decir,
aquellos para los que `x - 1` **no** está en el conjunto, y avanza `x + 1, x + 2, ...` mientras existan. Así cada valor se visita
como mucho dos veces en total (una al recorrer el conjunto y otra dentro de una única cuenta).

## Solución
`values = set(nums)`. Para cada `x` con `x - 1 not in values`, se cuenta cuántos `x + k` consecutivos existen y se guarda el máximo.
Cada elemento pertenece a exactamente una secuencia y solo se recorre dentro de la cuenta que empieza en su inicio, así que el
trabajo total es **O(n)** en tiempo y **O(n)** en memoria (el `set`), aunque haya un `while` dentro de un `for`.

Errores típicos: arrancar la cuenta desde cada elemento sin comprobar `x - 1` (degenera en O(n²) con una secuencia larga);
buscar con `x + 1 in nums` sobre la **lista** (cada `in` es O(n)); no tratar los duplicados al ordenar (en `[1, 2, 2, 3]` un recorrido
ingenuo rompe la racha en el segundo `2` y devuelve 2 en vez de 3); devolver el inicio o el final de la secuencia en vez de su longitud; olvidar la lista vacía.

Variantes de entrevista: "devuelve también la secuencia" (guarda el inicio del mejor caso); "¿y si los datos llegan en streaming?"
(`Union-Find` o un diccionario de extremos de intervalos que fusiona rachas al insertar); "¿y si los valores son enormes pero hay pocos?"
(el `set` no depende del rango, a diferencia de un array de booleanos).
