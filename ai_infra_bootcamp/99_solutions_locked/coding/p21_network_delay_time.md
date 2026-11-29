# p21 · Network Delay Time (Dijkstra)

## Hint 1
La señal llega a cada nodo por el camino de **menor peso total**, que no tiene por qué ser el de menos saltos. Si ya sabes la distancia
mínima a todos los nodos, ¿cuál es la respuesta? ¿Y cómo reconoces el caso "algún nodo no recibe nada"?

## Hint 2
**Dijkstra** con una cola de prioridad (`heapq`) de pares `(distancia, nodo)`: saca siempre el nodo con menor distancia conocida y relaja
sus aristas salientes (`dist[v] = min(dist[v], d + w)`). Una entrada del heap puede quedar obsoleta si después se encontró un camino mejor:
descártala al sacarla (`if d > dist[u]: continue`) en vez de buscarla y borrarla. La respuesta es el máximo de `dist[1:]`, o `-1` si queda alguno en infinito.

## Solución
Construye listas de adyacencia, inicializa `dist[k] = 0` y el resto a infinito, y ejecuta Dijkstra con `heapq`. Cada arista provoca como mucho un `push`
y cada `push` cuesta O(log E), así que el tiempo es **O(E log V)** (≈ O(E log E)), con memoria **O(V + E)**. Es correcto porque los pesos son no negativos:
cuando un nodo sale del heap con su menor distancia, ningún camino posterior puede mejorarla. La señal llega a todos los nodos cuando llega al último,
de ahí el máximo de las distancias mínimas.

Errores típicos:
- BFS "por saltos" (cola FIFO sin pesos): devuelve el camino con menos aristas, no el de menor peso.
- Dijkstra O(V²) (buscar el mínimo recorriendo todos los nodos) o Bellman-Ford O(V·E): correctos pero demasiado lentos con 20 000 nodos y 100 000 aristas.
- Olvidar descartar las entradas obsoletas del heap: sigue siendo correcto pero reexpande nodos de más.
- Devolver `max(dist)` sin comprobar el infinito (o incluir el índice 0 sin usar de `dist`): da `inf` o `0` en lugar de `-1`.
- Ignorar las aristas dirigidas (añadir también `v → u`), o los pesos 0 (no uses `0` como "sin arista" ni `if dist[v]:` como "visitado").
- No tener en cuenta las aristas paralelas: hay que quedarse con la más barata (la relajación lo hace sola).

Variantes de entrevista: "reconstruye el camino concreto" (guarda el predecesor de cada nodo); "¿y con pesos negativos?" (Bellman-Ford, o detección de ciclos negativos);
"¿y si el grafo es una cuadrícula con pesos pequeños?" (Dial / BFS con cubos); "camino más barato con a lo sumo K paradas" (Bellman-Ford limitado o Dijkstra con estado `(nodo, paradas)`);
"¿cómo escalaría a un grafo que no cabe en memoria?" (Dijkstra bidireccional, A* con heurística, contraction hierarchies).
