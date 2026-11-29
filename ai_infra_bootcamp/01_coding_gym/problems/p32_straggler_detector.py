"""p32 · Detector de stragglers en telemetría de clúster GPU

## Enunciado
En un entrenamiento síncrono, **una sola GPU lenta** (térmica, ECC, enlace degradado, vecino ruidoso) arrastra a todo el
clúster: cada *all-reduce* espera a la más lenta. Implementa `StragglerDetector`, que recibe tiempos de paso por GPU
(p. ej. derivados de métricas DCGM) y dice qué GPUs son *stragglers*.

**API**
- `StragglerDetector(window, k, patience, stale_after, time_fn=time.monotonic)`.
  `ValueError` si `window < 1`, `patience < 1`, `k <= 0` o `stale_after <= 0`.
- `observe(gpu_id: str, step_time: float, ts: float | None = None) -> bool`: registra el tiempo de un paso (segundos) de la
  GPU `gpu_id`. `ts` es el instante de la muestra (si es `None`, se usa `time_fn()`); `ts` y `time_fn` comparten escala
  (segundos). Devuelve `True` si la muestra se aceptó. Una muestra con `step_time` **no finito** (`nan`, `inf`, `-inf`) o
  **`<= 0`** se **descarta**: devuelve `False`, no entra en la ventana y **no** refresca el último `ts` de esa GPU.
- `stragglers() -> list[str]`: ids de las GPUs straggler **ordenados** (orden normal de `str`). Lista nueva en cada llamada.
- `stale_gpus() -> list[str]`: ids de las GPUs que dejaron de reportar (ver abajo), ordenados.

**Regla (exacta)**
1. *Ventana y media móvil.* Cada GPU guarda sus últimas `window` muestras aceptadas. Cuando tiene `window` muestras
   (ventana llena), cada muestra nueva produce una **media móvil**: la media de esas `window` muestras. Una GPU sin ventana
   llena nunca ha producido media: está "calentando" y no participa en nada. De cada GPU se recuerdan sus últimas
   `patience` medias móviles (las más recientes).
2. *Activa o stale.* Con `ahora = time_fn()` en el momento de llamar a `stragglers()`/`stale_gpus()`, una GPU está **stale**
   si `ahora - ts_última_muestra_aceptada > stale_after` (estrictamente mayor). Las GPUs stale no cuentan en la estadística
   del clúster ni pueden ser stragglers; si vuelven a reportar, vuelven a estar activas conservando sus datos.
   Una GPU sin ninguna muestra aceptada no existe para el detector (ni activa ni stale).
3. *Estadística robusta del clúster.* Sea `M` el conjunto de **últimas medias móviles** de las GPUs activas que ya tienen
   alguna. Si `len(M) < MIN_GPUS` (3), no hay base estadística: `stragglers() == []`. Si no:
   `mediana = median(M)` (mediana estándar: con un número par de elementos, la media de los dos centrales),
   `mad = median(|m - mediana| para m en M)`,
   `sigma = max(MAD_SCALE * mad, MIN_REL_SIGMA * mediana)` (el suelo evita que MAD = 0 marque como straggler a cualquier
   GPU 1 ms más lenta) y `umbral = mediana + k * sigma`. Las constantes `MIN_GPUS`, `MAD_SCALE` y `MIN_REL_SIGMA` ya
   están definidas abajo.
4. *Straggler.* Una GPU activa es straggler si ha acumulado **`patience` medias móviles** y **todas** ellas son
   **estrictamente mayores** que el umbral actual. (Una media móvil por muestra nueva: `patience` "ventanas consecutivas".)

## Ejemplos
```python
clock = FakeClock()
det = StragglerDetector(window=3, k=3.0, patience=2, stale_after=60.0, time_fn=clock)
for _ in range(3):                                  # 3 rondas: ventanas llenas, 1 sola media por GPU
    for g in ("g0", "g1", "g2"):
        det.observe(g, 1.0)
    det.observe("g3", 2.0)
det.stragglers()      # → []        (g3 solo lleva 1 media; patience=2)
for g in ("g0", "g1", "g2"):
    det.observe(g, 1.0)
det.observe("g3", 2.0)                              # 4.ª ronda: 2.ª media de g3
det.stragglers()      # → ["g3"]    (M = [1,1,1,2]: mediana 1, mad 0, sigma = 0.05, umbral 1.15 < 2.0)
clock.advance(61.0)   # nadie reporta durante 61 s > stale_after
det.stragglers()      # → []        (todas stale: M vacío)
det.stale_gpus()      # → ["g0", "g1", "g2", "g3"]
```

## Restricciones
- Hasta 1 000 GPUs, 500 pasos cada una, `window <= 100`, `patience <= 20`.
- `observe` no puede recalcular estadísticas del clúster entero (hay 500 000 llamadas): déjalo para `stragglers()`.
- Solo stdlib. Sin dependencias de NumPy.

## Complejidad esperada
`observe`: **O(window)** como mucho (O(1) con suma incremental). `stragglers()`: **O(G log G)** con G = GPUs
(medianas) más **O(G · patience)**. Recalcular la mediana del clúster en cada `observe` es O(G log G) por muestra y no
pasa el test de rendimiento.

## Notas
- Una media móvil es sensible a *outliers*: un único pico de `step_time` contamina `window` medias consecutivas.
  Con `patience <= window` un pico aislado ya puede marcar a la GPU; si quieres ignorarlos, elige `patience > window`
  (o, en producción, usa la mediana de la ventana). El test lo comprueba con `window=3` y `patience=4`.
"""
from __future__ import annotations

import time
from typing import Callable

MIN_GPUS = 3  # menos GPUs activas con media y no hay estadística robusta
MAD_SCALE = 1.4826  # MAD * 1.4826 ≈ desviación típica si los datos fueran normales
MIN_REL_SIGMA = 0.05  # sigma mínima = 5 % de la mediana (suelo para MAD = 0)


class StragglerDetector:
    def __init__(
        self,
        window: int,
        k: float,
        patience: int,
        stale_after: float,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        raise NotImplementedError

    def observe(self, gpu_id: str, step_time: float, ts: float | None = None) -> bool:
        raise NotImplementedError

    def stragglers(self) -> list[str]:
        raise NotImplementedError

    def stale_gpus(self) -> list[str]:
        raise NotImplementedError
