# p13 · Find Median from Data Stream

## Hint 1
Mantener la lista ordenada es caro (cada inserción desplaza elementos) y reordenarla en cada consulta, peor. Pero la
mediana solo depende de **dos posiciones centrales**: ¿qué necesitas saber de la mitad inferior y de la mitad superior
de los datos para obtenerlas, sin tenerlos ordenados del todo?

## Hint 2
Parte el flujo en dos mitades con **dos heaps**: un **max-heap** con la mitad inferior y un **min-heap** con la superior
(en Python, un max-heap se simula guardando los valores negados). Invariantes: todo elemento de la mitad inferior es
`<=` todo elemento de la superior, y los tamaños difieren como mucho en 1 (la inferior nunca tiene menos). Las cimas de
ambos heaps son los elementos centrales: con tamaños distintos la mediana es la cima de la inferior; con tamaños iguales,
la media de las dos cimas.

## Solución
Dos heaps (`low` max-heap, `high` min-heap) equilibrados. `add_num`: se mete el número en `low`, se mueve el máximo de
`low` a `high` (así se respeta el orden entre mitades) y, si `high` queda con más elementos, se devuelve su mínimo a `low`.
Son un número constante de operaciones de heap: **O(log n)**. `find_median` solo mira las cimas: **O(1)**.
Memoria **O(n)**.

Errores típicos:
- Mantener una lista ordenada con `insort` (inserción O(n) por el desplazamiento) o ordenar en cada `find_median`.
- Olvidar negar los valores del max-heap, o negar de más al devolver la mediana.
- Devolver `int` cuando la cantidad es impar (`find_median` debe devolver `float`) o dividir con `//` en el caso par.
- Insertar en un heap sin comprobar que cada elemento de `low` sigue siendo `<=` los de `high` (la mediana sale mal con datos desordenados).
- Comparar medianas de flotantes con `==` tras sumar: usa tolerancia.

Variantes de entrevista: "¿y si todos los números están entre 0 y 100?" (un contador por valor, O(1) por inserción
y O(100) por consulta), "¿y si el 99 % está en ese rango?", mediana con **ventana deslizante** (LeetCode 480, necesita
borrado perezoso o un multiconjunto ordenado), percentiles arbitrarios en streaming con memoria acotada (ver p30).
