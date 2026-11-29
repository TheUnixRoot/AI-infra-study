# p32 · Detector de stragglers en telemetría de clúster GPU

## Hint 1
Hay dos escalas distintas: lo que le pasa a **una** GPU en el tiempo (ruido de un paso, tendencia) y cómo está esa GPU
**respecto al resto**. ¿Qué estadístico de "lo normal" no se estropea justo cuando el problema que buscas
(una GPU muy lenta) contamina los datos? Piensa en qué pasa con la media y la desviación típica si una GPU tarda 10x.

## Hint 2
Por GPU: una `deque(maxlen=window)` con las muestras y otra `deque(maxlen=patience)` con las últimas medias móviles (una por
muestra nueva, solo con la ventana llena). Para el clúster: **mediana** y **MAD** (mediana de las desviaciones absolutas)
de las últimas medias de las GPUs activas, con `sigma = max(1.4826·MAD, 5 % · mediana)` para que MAD = 0 no marque
ruido. Todo eso se calcula en `stragglers()`, **no** en `observe` (500 000 llamadas). Cuidado con los bordes:
`>` estricto, stale con `>` estricto, menos de 3 GPUs, muestras no finitas que no deben refrescar el `ts`.

## Solución
**Idea.** `observe` solo actualiza el estado local de una GPU: O(window) (O(1) con suma incremental, aunque recalcular
`sum(deque)` es más robusto frente a la deriva de coma flotante). `stragglers()` reúne las últimas medias de las GPUs
activas, ordena una vez para la mediana (O(G log G)), calcula la MAD (otra ordenación), fija el umbral
`mediana + k·sigma` y filtra las GPUs cuyas últimas `patience` medias lo superan todas.

**Por qué mediana + MAD y no media + desviación típica.** El outlier infla su propia desviación típica y se
**enmascara**: con una población de `n` valores el z-score máximo posible de un único valor es `(n−1)/√n`, que para
`n = 8` (un nodo DGX) es ≈ 2,5. Una GPU a 10x ni siquiera supera `media + 3σ` (con siete GPUs a 1 s y una a 10 s:
media 2,1, σ ≈ 3,0, umbral ≈ 11 > 10). La mediana y la MAD tienen punto de ruptura del 50 %: hasta que la mitad del
clúster esté mal, la referencia sigue siendo la "normalidad". El factor 1,4826 hace que la MAD sea comparable a una
desviación típica si los datos fueran normales. Por eso, si **la mayoría** del clúster es lenta, nadie es straggler:
es un problema global (red, datos, software), no de una GPU.

**Errores típicos.**
- Recalcular medianas del clúster en cada `observe`: O(G log G) por muestra → falla el test de rendimiento.
- MAD = 0 (clúster muy homogéneo) sin suelo: cualquier GPU un 0,1 % más lenta supera `mediana + k·0` y se marca.
- Incluir en la estadística a las GPUs stale (o a las que aún no tienen ventana llena): arrastran la mediana.
- Dejar que muestras `nan`/`inf` entren en la ventana: una sola `nan` envenena la media para siempre (y `nan > x` es
  siempre `False`, así que **nunca** se detecta). Tampoco deben contar como "latido" (refrescar el `ts`).
- Confundir `patience` con "veces en las que se llamó a `stragglers()`": es una propiedad de la serie temporal de la GPU,
  no del ritmo del consultante.
- Una media móvil con `patience <= window` marca un pico aislado (el pico permanece `window` medias en la ventana).

**Preguntas de entrevista.**
- *¿Cómo distinguirías un straggler (GPU mala) de un clúster con carga desigual (batches de distinto tamaño)?*
  Normaliza por trabajo (tokens/s en vez de segundos/paso) y compara entre GPUs del **mismo rol** (mismo stage de pipeline).
- *¿Mediana de la ventana en vez de media?* Más robusta a picos (un pico aislado no mueve la mediana), algo más cara
  (O(W log W) por muestra, de ahí el coste que anuncia el catálogo; se puede hacer con dos heaps o un `SortedList`).
- *¿Qué haces con la GPU que deja de reportar?* Aquí se excluye (stale); en producción es otra alerta distinta
  (nodo caído / exporter muerto) que debe sonar aunque no sea "straggler".
- *¿Y si hay 8 000 GPUs?* `stragglers()` incremental: mantener las medias en una estructura ordenada
  (árbol de Fenwick / `SortedList`) para la mediana en O(log G) y evaluar solo las GPUs cuyo estado cambió.
- *¿Qué métrica de DCGM usarías?* Tiempo de paso desde el *framework* (lo ve el usuario) y, para el diagnóstico,
  `DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_SM_CLOCK` (throttling), `DCGM_FI_DEV_XID_ERRORS` y los contadores de errores de NVLink.
