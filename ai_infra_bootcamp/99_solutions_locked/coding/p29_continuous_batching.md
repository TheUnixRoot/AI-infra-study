# p29 · Mini Continuous Batching Scheduler

## Hint 1
No es un problema de algoritmo ingenioso sino de **modelar bien el estado** y respetar el orden de las fases. ¿Qué necesitas saber de cada
petición en cada paso? (cuántos tokens ha generado, cuántos tienen KV calculado, cuántos bloques tiene reservados, cuál es su objetivo de prefill).
¿Qué colecciones necesitas para no recorrer nunca peticiones que aún no han llegado o que ya terminaron? Fíjate en que **solo** las peticiones
de `running` cuestan trabajo en un paso.

## Hint 2
Tres colas: `pending` (todas, ordenadas de forma estable por `arrival_step`; un `deque` del que sacas por la izquierda), `waiting` (`deque`:
llegadas y expulsadas; las expulsadas entran con `appendleft`) y `running` (lista en orden de admisión; la víctima de una preemption es `running.pop()`).
Por paso: llegadas → decode (con bucle de expulsión mientras falte un bloque) → continuar prefills → admisión FCFS (solo si no hubo preemption) →
fin de paso (contar tokens producidos, liberar las que acaban). Marca en cada secuencia si "produjo token en este paso" y resuelve todo al final del paso.
Detalles que deciden los tests: un token de decode pide bloque cuando `computed % block_size == 0` (antes de sumar); el objetivo de prefill en la
admisión es `prompt_len + generated`; si el sistema está vacío, salta el reloj a la siguiente llegada.

## Solución
Simulación por pasos con tres colas (ver `p29_continuous_batching.py`). Puntos clave:
- **Estado por secuencia**: `generated` se conserva al ser expulsada; `computed` y `blocks` vuelven a 0 (recompute). Tras la readmisión el prefill
  recalcula el KV de `prompt_len + generated` tokens y, al completarlo, produce el siguiente token: cada prefill **completado** y cada decode producen
  exactamente un token (una expulsión en mitad de un prefill troceado no produce ninguno).
- **Bloques**: en la admisión se reservan `ceil(objetivo / block_size)`; en decode, un bloque nuevo cuando el token que se procesa cae en la primera
  posición de un bloque. El pico de vida de una petición es `ceil((prompt_len + max_new_tokens - 1) / block_size)` (el KV del último token generado nunca
  se calcula), y eso es lo que valida `run`.
- **Preemption**: se expulsa siempre la admitida más recientemente (`running.pop()`, LIFO, como la política por defecto de vLLM V0 con recompute) y vuelve
  a la cabeza de `waiting`; en un paso con preemptions no se admite a nadie (si no, se podría readmitir en el mismo paso lo que se acaba de expulsar).
- **Admisión FCFS estricta**: si la cabeza no cabe, nadie la adelanta (evita la inanición de los prompts largos a costa de algo de utilización).
- **Coste**: cada paso toca solo las secuencias de `running` (≤ `max_seqs`) más las que cambian de cola, y los pasos ociosos se saltan:
  **O(pasos × activas + n log n)**. Recorrer todas las peticiones en cada paso es O(pasos × n) y no pasa el test de rendimiento.

Errores típicos:
- Mezclar el orden de fases (admitir antes de hacer decode, o continuar prefills después de admitir).
- Pedir el bloque de decode con `computed + 1` en lugar de `computed` (desplaza todas las asignaciones un token).
- Contar el primer token en el paso de admisión aunque el prefill no haya terminado (troceado).
- Al expulsar, perder `generated` (la petición volvería a generar desde cero) o no recalcular los generados (objetivo = solo `prompt_len`).
- Saltarse la cabeza de `waiting` cuando no cabe (deja de ser FCFS estricto).
- Recorrer `list(range(step))` o iterar paso a paso por huecos de miles de pasos sin trabajo.

Conexión con sistemas reales (lo que te preguntarán): esto es el *iteration-level scheduling* de Orca y el planificador de vLLM con PagedAttention.
TTFT = `first_token_step - arrival_step`, TPOT ≈ `(finish - first) / (max_new_tokens - 1)`. Subir `max_tokens_per_step` mejora el throughput de prefill
pero alarga cada paso (ITL de las que están en decode); el chunked prefill acota ese impacto. Variantes: preemption por **swap** a CPU en vez de recompute
(cuesta PCIe pero no FLOPs), **prioridades** (la víctima es la de menor prioridad), **prefix caching** (bloques compartidos con contador de referencias:
el objetivo de prefill excluye el prefijo ya cacheado) y **disaggregation** prefill/decode en pools distintos.
