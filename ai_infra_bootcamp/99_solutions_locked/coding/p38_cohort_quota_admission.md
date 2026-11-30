# p38 · Admisión con cuotas por equipo, préstamo y recuperación (estilo Kueue)

## Hint 1
Separa tres preguntas y escribe una función para cada una: (1) ¿**cabe** esta carga tal como está el clúster?, (2) si no cabe,
¿**tiene derecho** a echar a alguien? (solo si pide dentro de lo que le garantiza su cuota), y (3) ¿**a quién** echo y cuándo paro?
Para que (1) sea O(1), ¿qué contadores necesitas mantener al admitir y al liberar?

## Hint 2
Mantén `usage[q]` y `total` **incrementales** (suma al admitir, resta al liberar/expulsar) y un índice `admitidas[q]`.
Al empezar `schedule()`, congela la lista de pendientes ordenada por `(-prioridad, seq_submit)`. Para recuperar: junta las
admitidas de las **otras** colas con `usage > nominal`, ordénalas por `(prioridad, -seq_admisión)` y recórrelas con una copia
simulada de los usos: eliges una víctima solo si su cola sigue por encima de su nominal en la simulación; paras cuando
`total - liberado + g <= capacidad`. Si no llegas, descartas la simulación sin tocar nada.

## Solución
- **Corrección**: el orden congelado al inicio garantiza que una expulsada no se reconsidera en el mismo ciclo (evita que una
  carga entre y salga en bucle). Saltarse la carga que no cabe (en vez de parar) es el comportamiento `BestEffortFIFO` de
  Kueue; `StrictFIFO` bloquearía la cola en su cabeza.
- **Por qué solo se expulsa a quien presta**: la cuota nominal es una **garantía**. Quien está dentro de su nominal nunca pierde
  nada por una recuperación; quien presta sabe que esa capacidad es "de prestado". Y como la capacidad de la cohorte es la
  suma de los nominales, con un solo recurso la recuperación **siempre** encuentra sitio: lo que falta para que `q` llegue a su
  nominal está, como mucho, en lo que las otras colas tienen por encima del suyo. (Con varios recursos o *flavors* esto deja de
  cumplirse, y por eso la regla "si no basta, no expulses a nadie" sí importa en Kueue real.)
- **Elección de víctimas**: menor prioridad primero y, a igualdad, la admitida más recientemente (la que menos trabajo pierde,
  si no hay checkpoints). Es el mismo criterio que documenta Kueue para elegir candidatas.
- **Complejidad**: `submit`, `finish`, `usage`, `state` O(1). `schedule()` O(P log P) por ordenar las pendientes, y cada
  recuperación O(A log A) por ordenar sus candidatas.

Errores típicos:
- Recalcular el uso de cada cola sumando sus cargas en cada comprobación (O(P · A) por ciclo).
- Expulsar víctimas de la propia cola, o de colas que no están prestando, o seguir expulsando de una cola que ya bajó a su
  nominal (le quitas cuota garantizada).
- Expulsar "por si acaso" y luego descubrir que no cabe (las expulsiones deben simularse antes).
- Dejar que la carga expulsada vuelva a entrar en el mismo ciclo.

Variantes de entrevista: añade preemption **dentro** de la cola por prioridad (`withinClusterQueue: LowerPriority`); cambia a
`reclaimWithinCohort: LowerPriority` (solo recuperas de cargas menos prioritarias que la tuya); añade *fair sharing* (con varias
colas prestando, la víctima sale de la que tiene mayor cuota dominante por encima de su nominal, ver p37); y pregúntate qué
pasa con un job de 64 GPUs a medio entrenar: sin checkpoint, cada expulsión tira horas de cómputo.
