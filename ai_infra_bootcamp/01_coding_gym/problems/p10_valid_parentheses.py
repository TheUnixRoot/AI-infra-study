"""p10 · Valid Parentheses

## Enunciado
Dada una cadena `s` formada **solo** por los caracteres `(`, `)`, `[`, `]`, `{` y `}`, decide si es **válida**:
- Todo paréntesis que se abre debe cerrarse con otro **del mismo tipo**.
- Los paréntesis deben cerrarse en el **orden correcto**: el último en abrirse es el primero en cerrarse.
- Todo cierre debe corresponder a una apertura anterior que siga abierta (`")("` y `"())"` no son válidas).

La cadena vacía es válida. Devuelve un `bool`.

## Ejemplos
- `is_valid("()")` → `True`
- `is_valid("()[]{}")` → `True`
- `is_valid("{[]}")` → `True`
- `is_valid("(]")` → `False` (el tipo no coincide)
- `is_valid("([)]")` → `False` (orden de cierre incorrecto)
- `is_valid(")(")` → `False` (un cierre sin apertura previa)
- `is_valid("")` → `True`

## Restricciones
- `0 <= len(s) <= 1_000_000`; `s` solo contiene los seis caracteres indicados.
- El anidamiento puede llegar a cientos de miles de niveles: **no uses recursión**.

## Complejidad esperada
Tiempo **O(n)**, memoria **O(n)**. Una solución que elimine pares adyacentes una y otra vez
(`replace("()", "")` en bucle) es correcta en los casos pequeños pero falla el test de rendimiento.
"""
from __future__ import annotations


def is_valid(s: str) -> bool:
    raise NotImplementedError
