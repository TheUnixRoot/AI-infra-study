# p34 · Jobs en DAG: ciclos, niveles y ejecución paralela

## Hint 1
Para los niveles: ¿qué jobs pueden ejecutarse ya mismo? Cuando "terminan", ¿qué cambia para los demás? Si en algún momento no queda ninguno
ejecutable pero sí jobs pendientes, ¿qué estructura forman los pendientes? Para la simulación: el tiempo no avanza de 1 en 1, solo cambia algo
cuando **termina** un job. ¿Qué necesitas saber de cada job antes de empezar para decidir cuál arrancar primero?

## Hint 2
**Kahn por niveles**: grado de entrada = número de dependencias; el nivel 0 son los de grado 0; al "procesar" un nivel decrementas el grado de
sus dependientes y los que llegan a 0 forman el siguiente nivel (ordénalo). Si al final quedan jobs con grado > 0, hay un ciclo entre ellos: haz una
**DFS iterativa** (pila de iteradores + colores blanco/gris/negro) siguiendo "depende de"; al encontrar un nodo **gris**, el ciclo es el tramo del camino
actual desde ese nodo. **Simulación**: calcula el camino crítico en orden topológico inverso; luego dos heaps: `ready` con `(-crítico, nombre)` y
`running` con `(fin, nombre)`; avanza `t` al menor fin, saca **todos** los que acaban en `t`, libera dependientes y rellena workers libres.

## Solución
- `levels`: Kahn, O(V + E) más ordenar cada nivel (O(V log V) en total). El nivel de un job es 1 + el máximo nivel de sus dependencias, que es justo
  cuándo su grado llega a 0 en este recorrido por oleadas.
- Ciclo: si Kahn no procesa todos los jobs, los que quedan con grado > 0 contienen un ciclo (o dependen de uno). DFS iterativa desde ellos: una arista
  a un nodo gris es una arista hacia atrás y `path[path.index(nodo):] + [nodo]` es un ciclo concreto. O(V + E), sin recursión (cadenas de 40 000).
- `schedule`: es *list scheduling* con prioridad **HLFET** (Highest Level First with Estimated Times): el camino crítico desde el job hasta el final.
  Simulación por eventos con heaps: O((V + E) log V). Con workers ilimitados el makespan es el camino crítico del DAG; con 1 worker, la suma de duraciones.
  Cotas útiles: `makespan >= max(camino crítico, suma / workers)`; el greedy de lista está a menos de `2 - 1/m` del óptimo (Graham), y el óptimo es NP-duro.

Errores típicos:
- DFS recursiva: `RecursionError` en cadenas largas (y en el navegador antes).
- Buscar en cada nivel/evento los jobs listos recorriendo todos los jobs: O(V²).
- Olvidar los jobs que solo aparecen como dependencia, o contar dos veces una dependencia duplicada (el grado nunca llega a 0).
- Devolver "hay un ciclo" sin el ciclo, o un "ciclo" que incluye la cola acíclica que llevaba hasta él (`e -> a -> b -> c -> d -> b`).
- Elegir por duración del job en vez de por camino crítico, o arrancar jobs antes de liberar a todos los que terminan en el mismo instante.
- Avanzar el reloj de 1 en 1 (O(makespan) en vez de O(eventos)).

Variantes de entrevista: **reintentos** de jobs fallidos y propagación del fallo a los dependientes (skip downstream); recursos heterogéneos (jobs que piden
`k` GPUs: el greedy de lista con *backfilling*); DAG que cambia en caliente (añadir aristas con detección incremental de ciclos); ejecución real con
`concurrent.futures` o `asyncio` lanzando cada job cuando sus dependencias terminan; `graphlib.TopologicalSorter` (`prepare()`, `get_ready()`, `done()`)
es exactamente el bucle de Kahn incremental para ese caso.
