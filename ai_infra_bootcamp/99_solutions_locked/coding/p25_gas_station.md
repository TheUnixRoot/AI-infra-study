# p25 · Gas Station (greedy)

## Hint 1
Dos observaciones independientes. (1) ¿Qué te dice la **suma total** de `gas[i] - cost[i]` sobre si existe alguna salida?
(2) Si sales de `a` y te quedas sin combustible al ir de `b` a `b + 1`, ¿podría servir como salida alguna estación entre `a` y `b`?

## Hint 2
Recorre una vez acumulando `diff = gas[i] - cost[i]` en dos sumas: `total` (toda la vuelta) y `tank` (desde la salida candidata).
Cuando `tank < 0` en `i`, descarta de golpe todas las salidas entre la candidata e `i` (llegaste a cada una con depósito ≥ 0, así que
salir de ella con depósito 0 es igual o peor) y prueba `start = i + 1` con `tank = 0`. Al final: `start` si `total >= 0`, si no `-1`.

## Solución
Greedy en una pasada. Por qué es correcta:
- Si `total < 0`, ninguna salida funciona (en la vuelta completa se gasta más de lo que se carga).
- Si desde `a` el depósito se hace negativo por primera vez en `b`, cualquier `k` en `(a, b]` también falla antes de `b + 1`: al llegar a `k`
  desde `a` el depósito era ≥ 0, y salir de `k` con 0 nunca es mejor. Por eso se puede saltar directamente a `b + 1`.
- Si `total >= 0`, la última candidata `start` llega a la estación `n-1` con depósito `tank >= 0`. Le falta el tramo `0 .. start-1`, formado por
  bloques descartados, cada uno de suma negativa. Lo que queda por recorrer de ese tramo desde cualquier punto es negativo, así que cada prefijo del tramo
  suma al menos lo que el tramo entero: el depósito al recorrerlo es siempre `>= tank + suma(0..start-1) = total >= 0`.
Tiempo **O(n)**, memoria **O(1)**.

Errores típicos:
- Simular la vuelta desde cada estación: O(n²).
- Reiniciar en `start = i` en lugar de `i + 1` (la estación `i` es justo la que provocó el déficit).
- Olvidar la comprobación de `total` y devolver `start` aunque no haya solución (o devolver `n`, fuera de rango).
- Usar `tank <= 0` para reiniciar: descarta salidas válidas que llegan con el depósito exactamente a 0.

Variantes de entrevista: devolver **todas** las salidas válidas (sin la garantía de unicidad: mínimo de prefijos circulares);
depósito con **capacidad máxima** (el greedy deja de valer: hay que simular con el tope); "¿cuánto combustible extra mínimo hace falta?"
(`max(0, -total)` si puedes elegir salida); el mismo patrón de **suma de prefijos mínima** sirve para rotar un buffer circular hasta que ningún prefijo sea negativo.
