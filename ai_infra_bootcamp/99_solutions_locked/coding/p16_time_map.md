# p16 · Time Based Key-Value Store

## Hint 1
Como los `set` de una clave llegan con timestamps crecientes, los valores de cada clave **ya están ordenados por tiempo**
sin que tengas que ordenar nada. Si por clave guardas el historial en orden, ¿qué algoritmo clásico encuentra "el último
elemento menor o igual que X" sin recorrerlo entero?

## Hint 2
Guarda por clave una lista de timestamps y otra (paralela) de valores, o una lista de pares `(timestamp, valor)`.
`set` es un `append` (O(1)). `get` es una **búsqueda binaria**: con `bisect_right(timestamps, t)` obtienes cuántos
timestamps son `<= t`; si es 0 no había nada aún (`""`), y si no, el valor está en el índice `i - 1`.

## Solución
Diccionario `clave -> historial ordenado` y búsqueda binaria en `get`. `bisect_right(times, t)` devuelve el punto de
inserción a la derecha de los timestamps iguales a `t`, así que `i - 1` es el índice del mayor timestamp `<= t`
(el caso `i == 0` significa que `t` es anterior al primer valor). `set` cuesta **O(1)** amortizado, `get` **O(log n)**,
y la memoria es **O(total de valores)**. Si en lugar de dos listas paralelas usas una lista de tuplas `(ts, valor)`,
`bisect_right(items, t, key=lambda p: p[0])` (Python 3.10+) busca solo por timestamp.

Errores típicos:
- `get` que recorre el historial desde el final (O(n)): correcto pero lento con 100 000 valores por clave.
- Usar `bisect_left` y olvidar el caso de igualdad exacta (`get("foo", 4)` debe devolver el valor del instante 4).
- Devolver `values[i]` en lugar de `values[i - 1]` o no tratar `i == 0` (índice -1 devolvería el último valor).
- Descontar `timestamp` de uno en uno buscando un `set` exacto: depende del rango de los timestamps (hasta 10^9).
- Compartir las listas entre claves (un único historial global) o inicializar el diccionario fuera de `__init__`.

Variantes de entrevista: "¿y si los `set` pueden llegar desordenados?" (inserción con `insort`, O(n), o un árbol
balanceado / lista ordenada por bloques), "¿y si hay que borrar versiones antiguas (TTL)?", "snapshot array"
(LeetCode 1146) y versionado de modelos o configuraciones por instante.
