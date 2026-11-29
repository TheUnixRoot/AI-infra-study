# p20 · Course Schedule II (Topological Sort)

## Hint 1
Una tarea sin prerrequisitos pendientes se puede ejecutar ya. ¿Qué cambia para el resto cuando ejecutas una tarea?
¿Cómo te das cuenta, al final, de que el grafo tenía un ciclo?

## Hint 2
**Algoritmo de Kahn**: construye, para cada `b`, la lista de tareas que dependen de él, y cuenta cuántos prerrequisitos le faltan a cada `a`.
Mete en una cola (`deque`) las tareas con contador 0; al sacar una, añádela al orden y resta 1 al contador de sus dependientes
(si llega a 0, a la cola). Si al terminar el orden tiene menos de `num_courses` tareas, las que faltan están en un ciclo.
Los pares repetidos se cuentan dos veces al sumar **y** dos veces al restar: mantén ambas operaciones simétricas.

## Solución
Kahn en tiempo **O(V + E)** y memoria **O(V + E)**: cada arista se recorre una vez al construir el grafo y una vez al ejecutar su origen,
y cada nodo entra y sale de la cola una sola vez. Es correcto porque una tarea solo entra en la cola cuando todos sus prerrequisitos ya
están en el orden; si quedan tareas sin ordenar, todas ellas tienen algún prerrequisito que nunca llegó a ejecutarse, lo que solo es posible
dentro de un ciclo (o dependiendo de uno), así que se devuelve `[]`.

Errores típicos:
- `list.pop(0)` como cola: cada extracción es O(n) → cuadrático cuando hay muchas tareas listas a la vez. Usa `collections.deque`.
- Buscar "la siguiente tarea sin dependencias" recorriendo todos los nodos o todas las aristas en cada paso: O(V·E) / O(V²).
- DFS recursivo para el orden postfijo: `RecursionError` con cadenas de miles de tareas (una versión iterativa con pila y tres estados sí vale).
- Usar `set` para la adyacencia pero contar los pares repetidos en el contador de entrada: la tarea nunca llega a 0 y se devuelve `[]` por error.
- Olvidar las tareas sin ninguna arista (deben salir también) o devolver `None` en vez de `[]` ante un ciclo.
- Olvidar que `[a, a]` es un ciclo (con Kahn sale solo, porque `a` nunca llega a contador 0).

Variantes de entrevista: "¿y si hay que devolver *todos* los órdenes válidos?" (backtracking sobre Kahn); "dame el orden lexicográficamente menor"
(cola de prioridad en lugar de cola FIFO); "agrupa las tareas por oleadas que pueden ejecutarse en paralelo" (Kahn por niveles);
"detecta y devuelve un ciclo concreto" (DFS con colores y pila de recursión); orden en un grafo que cambia dinámicamente (orden topológico incremental).
Con `graphlib.TopologicalSorter` el ciclo lanza `CycleError`: hay que capturarla y traducirla a `[]`.
