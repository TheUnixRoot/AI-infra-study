# p35 · Retry con Exponential Backoff + Full Jitter + Circuit Breaker

## Hint 1
Separa las tres piezas. El retry es un bucle con un contador y una decisión por excepción (¿reintentable?, ¿quedan intentos?). El *jitter* existe para
que mil clientes que fallaron a la vez **no** vuelvan a la vez: ¿de qué intervalo sacas la espera? El breaker es una **máquina de estados** con tres
estados: ¿qué guarda cada uno y qué evento provoca cada transición? ¿Hace falta guardar el estado "half_open" o se puede deducir del reloj?

## Hint 2
- Espera: `rng.uniform(0, min(cap, base * 2 ** k))` con `k` = fallos previos; no duermas tras el último intento; `raise RetryError(...) from exc`.
- Captura en orden: primero `CircuitOpenError` (relanzar), luego `retry_on` (reintentar); lo demás ni lo captures.
- Breaker: guarda `opened` (bool), `opened_at`, `failures` y `trial_in_progress`. `half_open` se **deduce**: abierto y `clock() - opened_at >= timeout`.
  En `call`: con el lock decides y marcas la prueba; **sueltas el lock**; ejecutas `fn`; con el lock otra vez actualizas el estado según el resultado.

## Solución
- **Full Jitter** (AWS Architecture Blog): `sleep = random_between(0, min(cap, base * 2^attempt))`. Frente al backoff exponencial puro, que hace que los
  clientes reintenten sincronizados en oleadas, reparte uniformemente los reintentos y minimiza el trabajo total del servidor; el `cap` evita esperas absurdas.
- **retry**: O(1) por intento; el número de esperas es `intentos - 1`. Encadenar con `from` conserva la traza original para el diagnóstico.
- **CircuitBreaker** (patrón de Azure Architecture Center): closed → open al llegar a `failure_threshold` fallos consecutivos; open rechaza sin llamar
  (falla rápido y da aire al backend); tras `recovery_timeout` deja pasar **una** prueba (half-open); éxito → closed, fallo → open con ventana nueva.
  El lock protege solo las transiciones; la llamada a `fn` va fuera, así una `fn` lenta no serializa a todos y una llamada anidada no hace *deadlock*
  (con `threading.Lock` no reentrante, mantenerlo durante `fn` se cuelga en la llamada anidada). Memoria y tiempo O(1).

Errores típicos:
- `rng.uniform(0, base * 2**k)` sin `cap`, o `min(cap, base) * 2**k`; dormir también después del último intento.
- `except Exception` que se traga la `CircuitOpenError` y la reintenta (o la envuelve en `RetryError`).
- `raise RetryError(...)` sin `from`: se pierde la causa.
- Contar fallos totales en lugar de **consecutivos** (un éxito debe reiniciar el contador).
- No reiniciar la ventana cuando falla la prueba en half-open (se quedaría half-open para siempre).
- Mantener el lock mientras se ejecuta `fn`, o no tener lock (dos hilos ejecutan la prueba a la vez).
- `time.sleep`/`time.time` directos en vez de los inyectados (`time.time` además no es monótono: usa `time.monotonic`).

Variantes de entrevista: reintentar solo errores **idempotentes** o con *idempotency key* (un `POST` de generación no se reintenta a ciegas);
respetar `Retry-After` de un 429/503; **presupuesto de reintentos** (p. ej. ≤ 10 % del tráfico) para no amplificar una caída; *Decorrelated Jitter*;
breaker por **tasa de error en ventana** en lugar de fallos consecutivos; un breaker **por backend/réplica** en el balanceador (Envoy: *outlier detection*);
versión `async` con `asyncio.sleep` y `asyncio.Lock`.
