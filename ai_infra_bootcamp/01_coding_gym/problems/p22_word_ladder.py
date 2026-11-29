"""p22 · Word Ladder (BFS)

## Enunciado
Una **secuencia de transformación** de `begin_word` a `end_word` usando un diccionario `word_list` es una lista de palabras
`begin_word → w1 → w2 → … → end_word` tal que:
- palabras consecutivas se diferencian en **exactamente una letra** (misma posición, letra distinta),
- cada palabra posterior a `begin_word` (incluida `end_word`) pertenece a `word_list`.

`begin_word` **no** tiene por qué estar en `word_list`. Devuelve el **número de palabras** de la secuencia **más corta**
(contando `begin_word` y `end_word`), o `0` si no existe ninguna secuencia. No modifiques `word_list`.

## Ejemplos
- `ladder_length("hit", "cog", ["hot", "dot", "dog", "lot", "log", "cog"])` → `5` (`hit → hot → dot → dog → cog`)
- `ladder_length("hit", "cog", ["hot", "dot", "dog", "lot", "log"])` → `0` (`cog` no está en la lista)
- `ladder_length("a", "c", ["a", "b", "c"])` → `2`
- `ladder_length("hit", "hot", ["hot"])` → `2`

## Restricciones
- Todas las palabras tienen la misma longitud `L`, con `1 <= L <= 10`, y solo contienen letras minúsculas `a-z`.
- `begin_word != end_word`. `0 <= len(word_list) <= 10_000`; `word_list` puede contener palabras repetidas.

## Complejidad esperada
Tiempo **O(N · L²)** (N palabras de longitud L), memoria **O(N · L)**. Comparar cada palabra con todas las demás (O(N² · L))
pasa los casos pequeños pero falla el test de rendimiento (10 000 palabras de longitud 6).
"""
from __future__ import annotations


def ladder_length(begin_word: str, end_word: str, word_list: list[str]) -> int:
    raise NotImplementedError
