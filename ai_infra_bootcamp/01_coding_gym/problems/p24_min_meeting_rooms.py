"""p24 · Meeting Rooms II (mínimo de salas / GPUs)

## Enunciado
Un planificador recibe `bookings`, una lista de reservas de GPU `[start, end]` (enteros, en segundos) **sin ordenar**.
Cada reserva ocupa **una** GPU durante el intervalo **semiabierto** `[start, end)`: la ocupa desde `start` incluido hasta
`end` excluido. Devuelve el **mínimo número de GPUs** necesario para atender todas las reservas sin que dos reservas
compartan GPU al mismo tiempo (es decir, el número máximo de reservas activas simultáneamente).

Reglas:
- Si una reserva termina justo cuando empieza otra (`end == start`), **pueden reutilizar la misma GPU**: `[1, 5]` y `[5, 8]` → 1 GPU.
- Si `bookings` está vacío, devuelve `0`.
- No modifiques `bookings` (ni la lista ni sus listas internas).

(Es el clásico *Meeting Rooms II* con salas = GPUs; la misma cuenta dimensiona un pool de réplicas o de conexiones.)

## Ejemplos
- `min_gpus([[0, 30], [5, 10], [15, 20]])` → `2`
- `min_gpus([[7, 10], [2, 4]])` → `1`
- `min_gpus([[1, 5], [5, 8], [8, 9]])` → `1` (se encadenan en la misma GPU)
- `min_gpus([[1, 10], [2, 9], [3, 8], [4, 7]])` → `4`
- `min_gpus([])` → `0`

## Restricciones
- `0 <= len(bookings) <= 200_000`.
- `-10^9 <= start < end <= 10^9` (cada reserva dura al menos 1 unidad; pueden repetirse y ser negativos).

## Complejidad esperada
Tiempo **O(n log n)**, memoria **O(n)**. Comparar cada reserva con todas las demás (O(n²)) pasa los casos pequeños pero falla
el test de rendimiento.
"""
from __future__ import annotations


def min_gpus(bookings: list[list[int]]) -> int:
    raise NotImplementedError
