"""p28 · Consistent Hashing Ring con nodos virtuales — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

import bisect
import hashlib
from typing import Iterable


class EmptyRingError(LookupError):
    """Se consultó un anillo sin ningún nodo."""


def _position(label: str) -> int:
    """Posición en el anillo de 2^64 puntos: primeros 8 bytes (big-endian) de SHA-256(UTF-8).

    No se usa `hash()`: para `str` está **salado por proceso** (PYTHONHASHSEED), así que dos réplicas del router
    discreparían sobre qué nodo es el «dueño» de una clave.
    """
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "big")


class HashRing:
    """Anillo de hash consistente con nodos virtuales y pesos.

    Estructura: dos listas paralelas ordenadas por posición (`_positions[i]` pertenece a `_owners[i]`).
    `get_node` es una búsqueda binaria (`bisect_left`) + un wrap-around: O(log(N·V)).
    """

    def __init__(self, nodes: Iterable[str] = (), vnodes: int = 100) -> None:
        if isinstance(vnodes, bool) or not isinstance(vnodes, int) or vnodes < 1:
            raise ValueError(f"vnodes debe ser un entero >= 1 (recibido {vnodes!r})")
        self._vnodes = vnodes
        self._weights: dict[str, int] = {}  # nodo -> peso, en orden de alta
        self._positions: list[int] = []
        self._owners: list[str] = []
        for name in nodes:
            self.add_node(name)

    # ------------------------------------------------------------------ altas y bajas
    def _labels(self, name: str, weight: int) -> Iterable[str]:
        return (f"{name}#{i}" for i in range(self._vnodes * weight))

    def add_node(self, name: str, weight: int = 1) -> None:
        if isinstance(weight, bool) or not isinstance(weight, int) or weight < 1:
            raise ValueError(f"weight debe ser un entero >= 1 (recibido {weight!r})")
        if name in self._weights:
            raise ValueError(f"el nodo {name!r} ya está en el anillo")
        for label in self._labels(name, weight):
            p = _position(label)
            i = bisect.bisect_left(self._positions, p)
            self._positions.insert(i, p)
            self._owners.insert(i, name)
        self._weights[name] = weight

    def remove_node(self, name: str) -> None:
        weight = self._weights.pop(name)  # KeyError si no existe (antes de tocar el anillo)
        for label in self._labels(name, weight):
            p = _position(label)
            i = bisect.bisect_left(self._positions, p)
            while self._owners[i] != name:  # colisión de posiciones con otro nodo (prácticamente imposible)
                i += 1
            del self._positions[i]
            del self._owners[i]

    # ------------------------------------------------------------------ consultas
    def _start(self, key: str) -> int:
        if not self._positions:
            raise EmptyRingError("el anillo no tiene nodos")
        i = bisect.bisect_left(self._positions, _position(key))
        return i if i < len(self._positions) else 0  # wrap-around

    def get_node(self, key: str) -> str:
        return self._owners[self._start(key)]

    def get_nodes(self, key: str, n: int) -> list[str]:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"n debe ser un entero >= 1 (recibido {n!r})")
        start = self._start(key)
        want = min(n, len(self._weights))
        total = len(self._positions)
        found: list[str] = []
        seen: set[str] = set()
        for step in range(total):
            owner = self._owners[(start + step) % total]
            if owner not in seen:
                seen.add(owner)
                found.append(owner)
                if len(found) == want:
                    break
        return found

    def nodes(self) -> list[str]:
        return list(self._weights)

    def __len__(self) -> int:
        return len(self._weights)

    def __contains__(self, name: object) -> bool:
        return name in self._weights
