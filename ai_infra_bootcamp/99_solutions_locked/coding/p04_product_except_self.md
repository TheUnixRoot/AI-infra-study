# p04 · Product of Array Except Self

## Hint 1
El producto de "todos menos `nums[i]`" es el producto de **lo que hay a su izquierda** por el producto de **lo que hay a su
derecha**. Piensa en cada mitad por separado: ¿puedes obtener todas las mitades izquierdas en una sola pasada reutilizando la anterior?

## Hint 2
Prefijos y sufijos acumulados. Primera pasada de izquierda a derecha guardando en `answer[i]` el producto de los elementos
anteriores a `i`. Segunda pasada de derecha a izquierda con una **sola variable** `suffix` que acumula el producto de los posteriores
y se multiplica sobre `answer[i]`. Así no necesitas arrays auxiliares: la propia salida hace de array de prefijos.

## Solución
`answer[i] = (nums[0] · … · nums[i-1]) · (nums[i+1] · … · nums[n-1])`. La pasada hacia delante deja en `answer[i]` el prefijo
y la pasada hacia atrás lo multiplica por el sufijo, que se mantiene en un escalar. Tiempo **O(n)** (dos pasadas), memoria extra
**O(1)** sin contar la lista de salida. No hace falta tratar los ceros aparte: el cero entra en los prefijos/sufijos como un factor
más y se propaga solo (con un cero solo se salva su propia posición; con dos o más todo es 0).

Errores típicos: calcular el producto total y dividir (falla con ceros y está prohibido); recalcular el producto de "todos menos i" en un
bucle anidado (O(n²)); crear dos listas `left` y `right` (válido, O(n) de memoria extra, pero la versión pedida es O(1)); olvidar que
`suffix` debe actualizarse **después** de usarlo en `answer[i]`, no antes.

Variantes de entrevista: "¿y si el resultado se pide módulo 10^9+7?" (los prefijos y sufijos siguen valiendo con cualquier módulo; la
división modular, en cambio, exigiría que no haya ceros y que el módulo sea primo, así que esta es la solución general); "¿y con una matriz?"
(prefijos/sufijos por filas y por columnas); "¿se puede paralelizar?" (sí: es un *scan* de prefijos, igual que `cumprod` en una GPU).
