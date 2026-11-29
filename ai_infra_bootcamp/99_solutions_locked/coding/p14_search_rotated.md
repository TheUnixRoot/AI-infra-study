# p14 · Search in Rotated Sorted Array

## Hint 1
Aunque el array esté rotado, si partes por la mitad en `mid`, **al menos una de las dos mitades está ordenada**
(la rotación solo "rompe" el orden en un punto). ¿Cómo sabes cuál? ¿Y cómo decides si `target` está dentro de ella?

## Hint 2
Búsqueda binaria con `lo`, `hi`, `mid`. Si `nums[mid] == target`, devuelve `mid`. Si `nums[lo] <= nums[mid]`, la mitad
izquierda está ordenada: si `nums[lo] <= target < nums[mid]` descarta la derecha (`hi = mid - 1`), si no descarta la
izquierda (`lo = mid + 1`). Si no, la derecha está ordenada: si `nums[mid] < target <= nums[hi]` descarta la izquierda,
si no, la derecha. Cuida el `<=` de `nums[lo] <= nums[mid]` (cuando `lo == mid`, la "mitad izquierda" es un solo elemento).

## Solución
Búsqueda binaria de una pasada: en cada paso una de las mitades está ordenada, se comprueba con dos comparaciones si el
objetivo está en ese rango ordenado y se descarta la mitad que no lo contiene. Se reduce el intervalo a la mitad cada vez:
**O(log n)** en tiempo y **O(1)** en memoria. La condición `nums[lo] <= nums[mid]` es la que detecta la mitad ordenada;
funciona porque los valores son **distintos** (con duplicados `nums[lo] == nums[mid]` no permite decidir y habría que
degradar a O(n) en el peor caso: LeetCode 81).

Errores típicos:
- Usar `<` en vez de `<=` en `nums[lo] <= nums[mid]`: falla con arrays de 1 o 2 elementos (`[3, 1]`, buscando `1`).
- Rangos mal cerrados (`nums[lo] < target < nums[mid]` descarta los extremos) o `while lo < hi` que olvida el último candidato.
- Buscar primero el mínimo (pivote) y luego recorrer linealmente: sigue siendo O(n). (Buscar el pivote con búsqueda
  binaria y luego otra búsqueda binaria sobre el tramo correcto sí es válido: dos pasadas O(log n).)
- Pasar `nums` a `sorted()` o hacer `nums.index(target)`: O(n log n) u O(n).
- Olvidar el array vacío (`hi = -1`) o devolver `None` en lugar de `-1`.

Variantes de entrevista: "encuentra el mínimo de un array rotado" (LeetCode 153), "con duplicados" (LeetCode 81/154),
"¿y si no sabes el tamaño?" (búsqueda exponencial) y búsqueda en una matriz ordenada (LeetCode 74).
