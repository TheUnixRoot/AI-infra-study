"""p02 · Group Anagrams

## Enunciado
Dada una lista de strings `strs`, agrúpalos de modo que todas las palabras de un mismo grupo sean
**anagramas** entre sí (las mismas letras con las mismas repeticiones, en cualquier orden).
Devuelve la lista de grupos; cada grupo es una lista con sus palabras.

## Ejemplos
- `group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"])` → `[["bat"], ["nat", "tan"], ["ate", "eat", "tea"]]`
- `group_anagrams([""])` → `[[""]]`
- `group_anagrams(["a"])` → `[["a"]]`
- `group_anagrams(["ab", "ba", "ab"])` → `[["ab", "ba", "ab"]]` (las repeticiones cuentan: cada aparición va a su grupo)

## Restricciones
- `0 <= len(strs) <= 10_000`; cada string tiene entre 0 y 100 caracteres, solo letras minúsculas `a-z`.
- Si `strs` está vacío devuelve `[]`. La cadena vacía `""` es anagrama de sí misma: todas las `""` forman un grupo.
- **Orden libre:** los grupos pueden salir en cualquier orden y las palabras dentro de cada grupo también.
  Los tests normalizan la salida (ordenan cada grupo y la lista de grupos) antes de comparar.
- Cada palabra de la entrada aparece exactamente una vez en la salida (con sus repeticiones).
- No modifiques `strs`.

## Complejidad esperada
Tiempo **O(n·k log k)** (o **O(n·k)** con otra firma), memoria **O(n·k)**, con `n = len(strs)` y `k` la longitud máxima.
Comparar cada palabra con todas las demás (O(n²·k)) pasa los casos pequeños pero falla el test de rendimiento.
"""
from __future__ import annotations


def group_anagrams(strs: list[str]) -> list[list[str]]:
    raise NotImplementedError
