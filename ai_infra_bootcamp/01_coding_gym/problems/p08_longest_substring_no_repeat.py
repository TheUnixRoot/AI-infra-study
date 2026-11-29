"""p08 · Longest Substring Without Repeating Characters

## Enunciado
Dado un string `s`, devuelve la **longitud** de la subcadena más larga que no contiene ningún carácter repetido.
Una subcadena es un trozo **contiguo** de `s` (no una subsecuencia).

## Ejemplos
- `length_of_longest_substring("abcabcbb")` → `3` (la subcadena `"abc"`)
- `length_of_longest_substring("bbbbb")` → `1` (la subcadena `"b"`)
- `length_of_longest_substring("pwwkew")` → `3` (la subcadena `"wke"`; `"pwke"` es una subsecuencia, no una subcadena)
- `length_of_longest_substring("")` → `0`

## Restricciones
- `0 <= len(s) <= 200_000`; puede contener cualquier carácter Unicode (letras, dígitos, símbolos, espacios).
  Las mayúsculas y minúsculas son caracteres distintos (`"a"` y `"A"` no se repiten).
- La cadena vacía devuelve `0`. Devuelve solo la longitud (un entero), no la subcadena.

## Complejidad esperada
Tiempo **O(n)**, memoria **O(min(n, tamaño del alfabeto))**. Probar todas las subcadenas o reiniciar el recuento desde cada posición
(O(n²) o peor) falla el test de rendimiento.
"""
from __future__ import annotations


def length_of_longest_substring(s: str) -> int:
    raise NotImplementedError
