# p18 · Validate Binary Search Tree

## Hint 1
Comparar cada nodo con su padre no es suficiente: el `3` que cuelga a la izquierda del `4` puede estar bien respecto a su padre
y, aun así, estar en el subárbol **derecho** del `5`. ¿Qué información tiene que "viajar" de un nodo a sus descendientes?
Y si miras las claves en el orden en que las lees de izquierda a derecha, ¿qué propiedad cumplen en un BST válido?

## Hint 2
Dos formas equivalentes, ambas **sin recursión** (la cadena degenerada tiene profundidad 50 000):
1. Recorrido **inorden iterativo** con una pila explícita: las claves deben salir **estrictamente crecientes**; basta recordar la anterior.
2. Pila de tuplas `(nodo, cota_inferior, cota_superior)`: al bajar por la izquierda la cota superior pasa a ser la clave del nodo; al bajar por la derecha, la inferior.
Usa `None` (o `±inf`) para "sin cota"; no uses `INT_MIN`/`INT_MAX` como centinelas porque las claves pueden valer justo eso.

## Solución
Recorrido inorden iterativo: se baja por la izquierda apilando nodos, se desapila, se compara la clave con la **anterior visitada**
(`<=` → inválido, así las repetidas también fallan) y se continúa por el hijo derecho. Si ninguna comparación falla, el árbol es un BST.
Es correcto porque el inorden de un BST es la secuencia ordenada de sus claves y, a la inversa, una secuencia inorden estrictamente creciente
implica que cada nodo respeta las cotas de todos sus antecesores.

Complejidad: tiempo **O(n)** (cada nodo se apila y desapila una vez), memoria **O(h)** (altura del árbol; O(n) en una cadena).

Errores típicos:
- Comparar solo con el hijo izquierdo y derecho (`left.val < node.val < right.val`): falla con `[5, 1, 4, None, None, 3, 6]`.
- Usar `<` en lugar de `<=` al comparar con la clave anterior: acepta claves repetidas.
- Inicializar `prev = -inf`/`INT_MIN` y comparar con `<=`: rechaza un árbol cuya clave mínima es justo `INT_MIN`.
- Recursión directa (`def dfs(node, lo, hi)`): `RecursionError` con una cadena de 50 000 nodos; subir `sys.setrecursionlimit` es una trampa
  (puede reventar la pila nativa, y más aún en el navegador).

Variantes de entrevista: "¿y si el árbol no cabe en memoria?" (inorden *Morris*, O(1) memoria extra, modifica enlaces temporalmente);
"¿y si los duplicados se permiten solo a la izquierda?" (ajusta la comparación `<=`/`<` según el lado); "recupera un BST en el que se han
intercambiado dos nodos" (mismo inorden, detectando las dos inversiones).
