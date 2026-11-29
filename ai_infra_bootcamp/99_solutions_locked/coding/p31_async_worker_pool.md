# p31 · Worker Pool asyncio con backpressure, timeouts y graceful shutdown

## Hint 1
Tienes dos "colas de espera" distintas: los **productores** que no caben (cola llena) y los **workers** que no tienen
nada que hacer (cola vacía). ¿Qué ocurre con los productores que están dormidos justo cuando alguien llama a
`shutdown`? Si no los despiertas, o se quedan colgados para siempre, o encolan trabajo en un pool que ya está cerrado.

## Hint 2
Lleva tú la contabilidad: una `deque` de trabajos pendientes y, para cada tipo de esperador, una cola FIFO de
`Future`s de un solo uso (`loop.create_future()`). Cada evento (hueco libre / trabajo nuevo) despierta **a uno**
(`set_result` sobre el primero que no esté cancelado), y quien despierta **revalida** la condición en un bucle
`while`. `shutdown` marca `closed`, despierta a todos los esperadores y espera a los workers con `asyncio.wait`
(que, a diferencia de `wait_for` sobre un `gather`, **no cancela nada** al vencer el plazo; la cancelación la decides tú).
Para el timeout por tarea, `asyncio.wait_for(tarea, task_timeout)` convierte la expiración en `TimeoutError`.

## Solución
**Idea.** El estado es: `pending` (deque FIFO acotada por `queue_size`), `producers` (futures de `submit` suspendidos),
`consumers` (futures de workers ociosos) y un flag `closed`.

- `submit`: bucle `while True`: si está cerrado, `PoolClosedError`; si hay hueco, encola (y despierta a un worker);
  si no, se apunta en `producers` y duerme. Al despertar **vuelve a evaluar** (puede que otro se haya colado, o que el
  pool se haya cerrado entretanto). `try_submit` es el mismo cuerpo sin la espera.
- Worker: `while True`: si no hay trabajo y está cerrado, termina; si no hay trabajo, duerme en `consumers`; si hay,
  saca el primero y despierta a **un** productor (hay hueco). Ejecuta la tarea con `wait_for`, y traduce el resultado a
  `future.set_result` / `set_exception` (con `if not future.done()` por si el llamador canceló el future).
- Timeout: `wait_for` cancela la tarea interna al vencer y lanza `TimeoutError`. Para no confundirlo con un
  `TimeoutError` que lance la propia tarea, comprueba que la tarea interna terminó **cancelada**.
- `shutdown`: marca `closed`, despierta a productores (verán `PoolClosedError`) y workers ociosos (verán "cerrado y
  sin trabajo" y saldrán). Con `drain=True` espera a los workers con `asyncio.wait(workers, timeout=...)`; si vence, o
  con `drain=False`, vacía la cola cancelando sus futures, cancela a los workers (las tareas en vuelo reciben
  `CancelledError` y se cuentan como `cancelled`) y **espera a que terminen de verdad** antes de retornar. La
  idempotencia sale de guardar la tarea de cierre y hacer `await asyncio.shield(...)` sobre ella.

**Complejidad.** O(1) por tarea: cada evento toca a un único esperador. Un `notify_all`/`Event.set()` que despierte a
todos los productores en cada hueco es O(P) por tarea (*thundering herd*): con 1 500 productores se nota en el
test de rendimiento.

**Errores típicos.**
- Usar `asyncio.Queue(maxsize)` y olvidar que un `put` suspendido **no se puede interrumpir limpiamente** al cerrar:
  el productor acaba encolando en un pool cerrado o se queda colgado.
- `drain` con `asyncio.wait_for(gather(*workers), timeout)`: al vencer cancela el `gather` y pierdes el control de qué
  se cancela y se cuenta; además el comportamiento varía entre versiones de Python.
- Cancelar los workers y retornar sin esperarlos: quedan tareas vivas "colgando" tras `shutdown`.
- `future.set_result` sobre un future ya cancelado por el llamador → `InvalidStateError` que mata al worker.
- Contar el timeout desde que se encola (penaliza a las tareas por esperar en cola, no por ser lentas).
- No decrementar/"ceder el turno" cuando cancelan a un esperador justo después de despertarlo: otro productor se
  queda dormido pese a haber hueco (ver `_suspend`).

**Preguntas de entrevista.**
- *¿Cómo evitas la inanición?* FIFO estricto en las dos colas de espera. Aun así un `try_submit` puede "colarse" en un
  hueco recién liberado antes de que el productor despertado reanude; si importa, entrega el hueco directamente al
  esperador (*handoff*) en vez de solo avisarle.
- *¿Y si una tarea ignora la cancelación?* `wait_for` esperará a que termine realmente la cancelación (no hay forma
  segura de matar una corrutina cooperativa); en producción: límite duro con un proceso/hilo aparte o un watchdog.
- *¿Qué elegirías, `queue_size` pequeño o grande?* Pequeño: el backpressure es lo que protege memoria y latencia;
  una cola enorme solo mueve el problema (tareas viejas que ya no interesan al llegar a un worker).
- *¿Cómo escala a varios procesos?* Un pool por proceso + un reparto previo (hash/least-loaded); la semántica de
  shutdown y backpressure es la misma.
