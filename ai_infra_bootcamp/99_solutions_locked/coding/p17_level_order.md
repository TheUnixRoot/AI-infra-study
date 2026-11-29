# p17 · Binary Tree Level Order Traversal

## Hint 1
Recorrer por niveles significa visitar primero todos los nodos a distancia 1 de la raíz, luego los de distancia 2, etc.
¿Qué estructura te da "el primero que entró es el primero que sale"? ¿Y cómo sabes dónde acaba un nivel y empieza el siguiente?

## Hint 2
BFS con una **cola** (`collections.deque`). Empieza con la raíz. En cada vuelta del bucle principal, guarda
`size = len(queue)`: esos `size` nodos son exactamente el nivel actual. Saca `size` nodos con `popleft()`, anota sus valores
en una lista y encola sus hijos no nulos (izquierdo primero). Al terminar el nivel, añade su lista al resultado.

## Solución
BFS por niveles con `deque`. Como los hijos se encolan detrás de todos los nodos del nivel actual, cuando empieza una vuelta
del `while` la cola contiene exactamente los nodos de un nivel; fijar `len(queue)` antes del `for` separa los niveles.
Cada nodo entra y sale de la cola una vez: **O(n)** tiempo y **O(w)** memoria extra (w = anchura máxima, hasta n/2 en un árbol
perfecto) además de la salida.

Errores típicos:
- Usar una `list` y `pop(0)`: cada extracción desplaza toda la lista, O(n²) en total (falla el test de rendimiento).
- Calcular `len(queue)` dentro del `for` o iterar sobre la cola mientras la modificas: mezclas niveles.
- Olvidar el árbol vacío (`root is None` debe devolver `[]`, no `[[]]` ni un error).
- Encolar los hijos `None` y fallar después al leer `node.val` (o dejar `None` colados en la lista de valores).
- Recursión DFS con profundidad como índice del nivel: es válida, pero con árboles degenerados de miles de niveles
  agota el límite de recursión de Python (o se escribe con una pila explícita).

Variantes de entrevista: "Zigzag Level Order" (LeetCode 103: alterna el sentido por nivel), "Right Side View" (LeetCode 199: último
de cada nivel), "Level Order Bottom-Up" (LeetCode 107), anchura máxima del árbol (LeetCode 662) y BFS multi-origen en grafos
o cuadrículas (ver p19).
