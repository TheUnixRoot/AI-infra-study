"""p16 · Time Based Key-Value Store

## Enunciado
Diseña una estructura `TimeMap` que guarde **varios valores por clave, cada uno con su marca de tiempo**,
y pueda recuperar el valor de una clave **tal como estaba en un instante dado**:

- `TimeMap()`: crea el almacén vacío.
- `set(key, value, timestamp)`: guarda `value` para `key` en el instante `timestamp`. No devuelve nada.
- `get(key, timestamp)`: devuelve el valor de `key` con el **mayor timestamp `<= timestamp`**
  (el último valor guardado hasta ese instante). Si `key` no existe o no hay ningún valor con timestamp `<= timestamp`,
  devuelve la cadena vacía `""`.

Garantía: para una misma clave, las llamadas a `set` llegan con timestamps **estrictamente crecientes**
(claves distintas son independientes: sus timestamps pueden entremezclarse en cualquier orden).
Los valores son cadenas no vacías.

## Ejemplos
```
tm = TimeMap()
tm.set("foo", "bar", 1)
tm.get("foo", 1)     # → "bar"
tm.get("foo", 3)     # → "bar"   (el último valor con timestamp <= 3 es el del instante 1)
tm.set("foo", "bar2", 4)
tm.get("foo", 4)     # → "bar2"
tm.get("foo", 5)     # → "bar2"
tm.get("foo", 3)     # → "bar"   (el pasado no cambia)
tm.get("foo", 0)     # → ""      (todavía no había nada)
tm.get("baz", 1)     # → ""      (la clave no existe)
```

## Restricciones
- Claves y valores: cadenas; `1 <= timestamp <= 10^9` en `set` y `0 <= timestamp <= 10^9` en `get`.
- Hasta `300_000` llamadas en total; una misma clave puede acumular `100_000` o más valores.
- No te apoyes en que los timestamps sean pequeños o consecutivos.

## Complejidad esperada
`set` en **O(1)** (amortizado) y `get` en **O(log n)** (n = valores de esa clave); memoria **O(total de valores)**.
Recorrer los valores de la clave uno a uno en cada `get` (o descontar el timestamp de uno en uno) es correcto
con pocos datos pero falla el test de rendimiento.
"""
from __future__ import annotations


class TimeMap:
    def __init__(self) -> None:
        raise NotImplementedError

    def set(self, key: str, value: str, timestamp: int) -> None:
        raise NotImplementedError

    def get(self, key: str, timestamp: int) -> str:
        raise NotImplementedError
