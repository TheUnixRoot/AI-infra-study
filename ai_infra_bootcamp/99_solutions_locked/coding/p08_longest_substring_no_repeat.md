# p08 · Longest Substring Without Repeating Characters

## Hint 1
Piensa en una **ventana** `[start, i]` que va creciendo por la derecha mientras no tenga repetidos. Cuando el carácter que entra ya
estaba en la ventana, no hace falta empezar de cero: ¿hasta dónde tendrías que avanzar el extremo izquierdo para volver a tener una ventana válida?

## Hint 2
Guarda en un diccionario el **último índice** de cada carácter. Al llegar a `s[i]`, si su última aparición `j` está dentro de la ventana
(`j >= start`), salta `start` a `j + 1` directamente, sin avanzar de uno en uno. Actualiza `last_seen[s[i]] = i` y la mejor longitud
`i - start + 1`. Cuidado con los índices antiguos que ya quedaron fuera de la ventana: no deben mover `start` hacia atrás.

## Solución
Ventana deslizante con salto: cada carácter se procesa una vez y `start` solo avanza, así que el coste es **O(n)** en tiempo y
**O(k)** en memoria, con `k` el tamaño del alfabeto (acotado por `n`). La condición `j >= start` es la clave: sin ella, en `"abba"`, al
leer la última `a` el diccionario recuerda `a` en el índice 0, que ya no pertenece a la ventana `"ba"`, y `start` retrocedería y daría 3 en lugar de 2.

Errores típicos: olvidar `j >= start` (falla con `"abba"` y `"tmmzuxt"`); calcular la longitud como `i - start` en vez de `i - start + 1`;
reiniciar el recuento desde cada posición con un `set` (O(n²) en el peor caso) o mirar `len(set(s[i:j]))` para cada par (O(n³));
sacar de un `set` caracteres uno a uno con un bucle `while` (correcto, también O(n) amortizado, pero más lento que el salto directo); devolver la subcadena en lugar de la longitud.

Variantes de entrevista: "devuelve también la subcadena" (guarda el `start` del mejor); "a lo sumo `k` caracteres distintos" (ventana con un contador por
carácter); "¿y si el stream es infinito?" (la ventana y el diccionario ya son O(k) de memoria; se emite la mejor longitud conforme avanza);
"¿y con alfabeto ASCII?" (un array de 128 posiciones en lugar de un `dict`).
