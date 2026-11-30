# p36 · Ciclo de vida de un job: submit idempotente, reintentos, preemption y cancelación

## Hint 1
Dibuja la máquina de estados y escribe, para cada operación, **desde qué estados** está permitida y a cuál lleva. Casi todo el
problema es esa tabla; lo demás son dos preguntas de diseño: ¿cómo reconoces en O(1) que un `submit` es un reintento del
cliente? y ¿cómo listas los jobs `RUNNING` sin recorrer los 100 000 que ya terminaron?

## Hint 2
Tres estructuras: `jobs: id → registro` (estado, intento, preemptions, historial, copia del spec), `by_key: clave → id`
(comparas el spec guardado con `==` para distinguir "reintento" de "conflicto") y un **índice por estado**
`state → conjunto de ids` que actualizas en cada transición (un `dict` usado como conjunto ordenado: meter y sacar en O(1)).
Centraliza las transiciones en una función `_move` que actualiza el índice y el historial, y valida el estado de origen
**antes** de tocar nada (si lanzas `InvalidTransition` el job no puede quedar a medias).

## Solución
- **Idempotencia**: la clave apunta al id; si el spec guardado es igual al nuevo, devuelves ese id aunque el job ya haya
  terminado (el cliente solo quiere saber "¿se creó mi job?"); si es distinto, `IdempotencyConflict`. Guardas una
  **copia profunda** del spec: si guardaras la referencia, el cliente podría mutarla y "cambiar" un job ya enviado (y la
  comparación de idempotencia dejaría de ser fiable).
- **Reintentos frente a preemption**: un fallo reintentable consume `attempt`; una preemption no, porque no es culpa del
  job (la plataforma lo expulsó). Distinguir clases de fallo (error del usuario → `FAILED` directo; error de
  infraestructura/XID → reintento; preemption → reencolar gratis) es exactamente lo que hacen `podFailurePolicy` en un
  `Job` de Kubernetes o `FailureConfig` en Ray Train.
- **Cancelación en dos fases**: un job sin pods se cancela al momento; uno en ejecución pasa a `CANCELLING` y solo es
  `CANCELLED` cuando el controlador confirma que los pods pararon (`finish`/`preempt`). Así nunca dices "cancelado" mientras
  la GPU sigue facturando. `cancel` es idempotente: el SDK puede reintentarlo sin miedo.
- **Complejidad**: O(1) por operación (más copiar el spec); `jobs(state)` ordena solo los k jobs de ese estado por su número de
  secuencia: O(k log k). `jobs()` sin filtro es el orden de inserción del dict.

Errores típicos:
- Buscar la clave de idempotencia recorriendo todos los jobs (O(n) por `submit`) o listar por estado filtrando todos los jobs.
- Ordenar ids como texto (`"job-10" < "job-2"`).
- Cambiar el estado y luego lanzar la excepción (el job queda corrupto) o añadir al historial operaciones que no cambian nada.
- Gastar un reintento en una preemption, o reintentar un job que se estaba cancelando.

Variantes de entrevista: ¿cómo lo harías persistente y con varias réplicas del plano de control? (estado en una BD con
transacción por transición y *compare-and-set* sobre `(id, estado esperado)`, o el propio objeto de Kubernetes con
`resourceVersion`); ¿cuánto tiempo guardas las claves de idempotencia? (TTL, p. ej. 24 h); ¿qué pasa si el controlador
muere entre "pods arrancados" y `start`? (reconciliación: el estado real manda y se recalcula en el siguiente ciclo).
