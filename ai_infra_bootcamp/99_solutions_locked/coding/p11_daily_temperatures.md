# p11 · Daily Temperatures (monotonic stack)

## Hint 1
La fuerza bruta mira, para cada día, los días siguientes hasta encontrar uno más cálido: mucho trabajo repetido.
Piensa al revés: cuando llega un día `i` más cálido, ¿a qué días anteriores les acaba de "resolver" la espera?
¿Y cuáles de los días anteriores siguen esperando?

## Hint 2
Recorre la lista una vez guardando en una **pila** los **índices** de los días que todavía no han encontrado un día
más cálido. Invariante: las temperaturas de esos días **no aumentan** de abajo arriba (pila monótona decreciente).
Al llegar el día `i`, mientras la cima sea más fría que `temperaturas[i]`, desapílala y escribe `i - j` en `answer[j]`;
después apila `i`. Los que queden en la pila al final tienen respuesta `0`.

## Solución
Pila monótona de índices. Cada índice se apila una vez y se desapila como máximo una vez, así que aunque haya un `while`
anidado dentro del `for`, el total es **O(n)** en tiempo y **O(n)** en memoria (la pila). Es correcta porque un día
queda en la pila exactamente mientras no haya aparecido otro más cálido, y el primer día que lo supera es el que lo desapila.

Errores típicos:
- Guardar temperaturas en la pila en vez de índices: pierdes la distancia.
- Usar `<=` en vez de `<` en la comparación: con temperaturas iguales (`[70, 70]`) escribirías un valor que debería ser `0`.
- Olvidar que los días que quedan en la pila deben dar `0` (basta con inicializar `answer` a ceros).
- Reescanear desde `i + 1` en cada día (incluso con `break` al primer más cálido): O(n²) en listas decrecientes o con muchos empates.
- Apoyarse en que las temperaturas van de 30 a 100 (un array "primer día con cada temperatura" no sirve con otros rangos).

Variantes de entrevista: "Next Greater Element" (LeetCode 496/503, circular), "Largest Rectangle in Histogram"
(LeetCode 84), "Stock Span Problem" (LeetCode 901) y "¿y si los datos llegan en streaming?" (la pila funciona online
para quien llega, pero la respuesta de un día solo se conoce cuando llega uno más cálido).
