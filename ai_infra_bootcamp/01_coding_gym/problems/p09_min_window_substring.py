"""p09 · Minimum Window Substring

## Enunciado
Dados dos strings `s` y `t`, devuelve la **ventana mínima** de `s`: la subcadena (trozo contiguo) más corta de `s` que contiene
todos los caracteres de `t`, **contando repeticiones** (con `t = "aab"` la ventana necesita al menos dos `a` y una `b`).
Si ninguna ventana de `s` lo cumple, devuelve `""`.

## Ejemplos
- `min_window("ADOBECODEBANC", "ABC")` → `"BANC"`
- `min_window("a", "a")` → `"a"`
- `min_window("a", "aa")` → `""` (`s` solo tiene una `a`)
- `min_window("abxba", "ab")` → `"ab"` (también `"ba"` mide 2, pero `"ab"` empieza antes)

## Restricciones
- `0 <= len(s), len(t) <= 200_000`; caracteres ASCII (letras, dígitos...). Las mayúsculas y minúsculas son distintas.
- `t` puede tener caracteres **repetidos**: la ventana debe contenerlos tantas veces como aparecen en `t` (puede tener más caracteres de los necesarios).
- Si `t` es vacío, o `s` es vacío, o `t` no cabe en `s`, devuelve `""`.
- **Desempate:** si hay varias ventanas con la longitud mínima, devuelve la que **empieza más a la izquierda**.
- Devuelve el string de la ventana, no sus índices.

## Complejidad esperada
Tiempo **O(n + m)** con `n = len(s)` y `m = len(t)`, memoria **O(tamaño del alfabeto)**. Probar todas las ventanas (O(n²) o peor)
pasa los casos pequeños pero falla los tests de rendimiento.
"""
from __future__ import annotations


def min_window(s: str, t: str) -> str:
    raise NotImplementedError
