# p09 · Minimum Window Substring

## Hint 1
Una ventana `[left, right]` que ya contiene todo `t` solo puede mejorar encogiéndose. Una que no lo contiene solo puede crecer por la derecha.
¿Puedes alternar ambos movimientos de modo que cada extremo recorra `s` **una sola vez**? Necesitarás saber, en O(1), si la ventana actual "cubre" `t`.

## Hint 2
Dos punteros y un contador de necesidades: `need[c]` = cuántas `c` pide `t` menos las que hay en la ventana (negativo si sobran), y `missing` = cuántos
caracteres de `t` (con repetición) aún faltan. Avanza `right`; cuando `missing == 0`, avanza `left` mientras el carácter que sale sea
prescindible (`need[s[left]] < 0`), anota la ventana y quita un carácter imprescindible para volver a buscar. Compara con `<` estricto para que el empate lo gane la ventana más a la izquierda.

## Solución
Ventana deslizante con contador. Cada carácter entra una vez por `right` y sale una vez por `left`, así que el coste es **O(n + m)** en tiempo
(construir el `Counter` de `t` cuesta O(m)) y **O(k)** en memoria, con `k` el tamaño del alfabeto. El truco es `missing`: en vez de comparar dos
diccionarios en cada paso (O(k)), se mantiene un entero que baja solo cuando entra un carácter que todavía hacía falta (`need[ch] > 0`) y sube al
sacar uno imprescindible. Las repeticiones de `t` salen solas: `need['a'] = 2` pide dos `a`, y la tercera ya no baja `missing`.

Errores típicos: comparar los dos `Counter` completos en cada paso (O(n·k) en vez de O(n));
decrementar `missing` por cada carácter de `s` que pertenece a `t` sin mirar si ya estaba cubierto (con `t = "aab"` sobrarían `a`);
usar `<=` en vez de `<` al actualizar el mejor (devuelve la última ventana empatada, no la primera); no encoger la ventana tras cubrir `t`;
usar un `set(t)` y perder las repeticiones; olvidar `t` vacío o `len(t) > len(s)`.

Variantes de entrevista: "ventana mínima que contiene una **subsecuencia** `t`" (programación dinámica); "alfabeto Unicode enorme" (el `dict` ya no depende del
tamaño del alfabeto); "`s` llega como stream" (la ventana se mantiene en una cola de índices; la memoria es la longitud de la ventana, no la de `s`).
