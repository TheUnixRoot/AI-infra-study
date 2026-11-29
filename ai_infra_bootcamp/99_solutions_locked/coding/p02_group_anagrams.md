# p02 · Group Anagrams

## Hint 1
¿Qué tienen en común todas las palabras de un mismo grupo y qué las distingue de las de otro? Busca una "firma"
(forma canónica) que sea **idéntica** para todos los anagramas y **distinta** para los que no lo son. Si tienes esa
firma, ¿hace falta comparar las palabras entre sí?

## Hint 2
Usa un diccionario `firma -> lista de palabras` y recorre `strs` una sola vez. La firma puede ser la palabra con sus
letras ordenadas (O(k log k)) o un recuento de las 26 letras (O(k)). Recuerda que la clave de un `dict` debe ser
hashable: una lista no vale, un `str` o una tupla sí.

## Solución
Agrupar por firma canónica: `"".join(sorted(word))` es la misma cadena para todos los anagramas de una palabra y distinta
para el resto. Con un `defaultdict(list)` se añade cada palabra a la lista de su firma y se devuelven los valores.
Tiempo **O(n·k log k)** (ordenar cada palabra de longitud `k`), memoria **O(n·k)**. Con una tupla de 26 contadores como clave
baja a **O(n·k)**, aunque con `k <= 100` la ordenación suele ser igual de rápida en CPython porque `sorted` va en C.

Errores típicos: usar `set(word)` como firma (pierde las repeticiones: `"aab"` y `"abb"` colisionan), sumar los códigos de
las letras (colisiones: `"ad"` y `"bc"` suman lo mismo), intentar usar una lista como clave del diccionario, comparar
cada palabra con todas las anteriores (O(n²·k)), y olvidarse de la cadena vacía o de las palabras repetidas.

Variantes de entrevista: "¿y si las palabras son Unicode?" (clave `tuple(sorted(Counter(word).items()))` o `sorted(word)`
sobre code points, y ojo con la normalización NFC/NFD); "¿y si hay tantas palabras que no caben en memoria?" (particionar
por hash de la firma entre workers: misma firma, mismo worker, igual que un shuffle de MapReduce).
