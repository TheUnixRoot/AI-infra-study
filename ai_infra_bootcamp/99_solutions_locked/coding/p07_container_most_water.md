# p07 · Container With Most Water

## Hint 1
Empieza con el contenedor más ancho posible (los dos extremos). Si quieres mejorar el área, el ancho solo puede disminuir al acercar
las líneas: ¿qué tendría que pasar con la altura? Fíjate en cuál de las dos líneas es la que **limita** la altura actual.

## Hint 2
Dos punteros, uno en cada extremo. En cada paso calcula el área y mueve hacia dentro el puntero de la línea **más baja**. Invariante: si
`h[lo] <= h[hi]`, cualquier otro contenedor que use `lo` con un extremo más cercano que `hi` tiene menos ancho y una altura que sigue
acotada por `h[lo]`, así que no puede superar el área actual; la línea `lo` ya no hace falta y se descarta.

## Solución
Dos punteros `lo`, `hi`. El área es `min(h[lo], h[hi]) * (hi - lo)`. Moviendo la línea más alta el ancho baja y la altura sigue acotada por la baja
(no puede mejorar); moviendo la más baja hay al menos una posibilidad de encontrar una línea mayor que compense el ancho perdido. Cada paso
descarta una línea, así que son `n - 1` pasos: **O(n)** en tiempo y **O(1)** en memoria. En caso de empate (`h[lo] == h[hi]`) vale mover cualquiera de los dos.

Errores típicos: probar todos los pares (O(n²)); mover el puntero de la línea **más alta** (pierde el óptimo); calcular el área con `max(...)`
en vez de `min(...)`; usar la distancia `hi - lo + 1` en vez de `hi - lo`; devolver los índices o la altura en lugar del área.

Variantes de entrevista: "Trapping Rain Water" (agua acumulada sobre muchas líneas, no entre dos; también se resuelve con dos punteros y el máximo
visto por cada lado); "¿y si las líneas tienen anchura?"; "demuestra que el algoritmo no se salta el óptimo" (es el invariante del Hint 2: cada línea
descartada no puede formar parte de un contenedor estrictamente mejor que el que ya se midió).
