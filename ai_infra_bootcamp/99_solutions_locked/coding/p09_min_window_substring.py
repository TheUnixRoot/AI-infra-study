"""p09 · Minimum Window Substring — solución de referencia (NO abrir antes de intentarlo)."""
from __future__ import annotations

from collections import Counter


def min_window(s: str, t: str) -> str:
    if not t or len(t) > len(s):
        return ""

    need = Counter(t)  # need[c] > 0: aún faltan c's; <= 0: la ventana ya tiene de sobra
    missing = len(t)  # cuántos caracteres de t (con repetición) aún no cubre la ventana
    best_start, best_len = 0, len(s) + 1
    left = 0

    for right, ch in enumerate(s):
        if need[ch] > 0:  # este carácter hacía falta
            missing -= 1
        need[ch] -= 1
        if missing == 0:  # ventana válida: encogerla por la izquierda todo lo posible
            while need[s[left]] < 0:  # sobra este carácter
                need[s[left]] += 1
                left += 1
            if right - left + 1 < best_len:  # '<' estricto: en un empate gana la más a la izquierda
                best_start, best_len = left, right - left + 1
            # sacar s[left] (imprescindible) para buscar otra ventana más a la derecha
            need[s[left]] += 1
            missing += 1
            left += 1

    return "" if best_len > len(s) else s[best_start:best_start + best_len]
