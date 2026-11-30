# p37 · Reparto justo multi-recurso entre equipos: Dominant Resource Fairness (DRF)

## Hint 1
Sigue el enunciado al pie de la letra: en cada paso solo necesitas saber **qué equipo tiene ahora la menor cuota dominante**.
Fíjate en que la cuota dominante de un equipo solo cambia cuando **ese** equipo recibe una tarea, y siempre crece en la
misma cantidad. ¿Qué estructura te da "el mínimo" sin recorrer los 1 000 equipos en cada paso?

## Hint 2
**Cola de prioridad** con `(cuota_dominante, nombre)`: sacas el mínimo; si su tarea cabe, la asignas y lo vuelves a meter con
`cuota + incremento` (el incremento de cada equipo es fijo: `max_r(d_r / C_r) / peso`); si no cabe, no lo vuelves a meter.
Para que las comparaciones sean exactas usa `Fraction`, o mejor aún enteros: multiplica todas las cuotas por
`P = mcm(capacidades)` y `W = mcm(pesos)`, y el incremento pasa a ser el entero `max_r(d_r · P / C_r) · W / peso`.

## Solución
- **Corrección**: es el llenado progresivo del artículo, con la variante de "saltar" al equipo que ya no cabe en lugar de parar
  todo. Como los recursos libres solo bajan, un equipo que no cabe no volverá a caber: sacarlo de la cola es seguro.
  El desempate por nombre sale gratis de comparar tuplas `(cuota, nombre)`.
- **Complejidad**: cada tarea asignada es un `pop` + `push`: O(log E), más O(R) para comprobar si cabe → O(T · (log E + R)),
  más O(E · R) para preparar los incrementos. Buscar el mínimo recorriendo todos los equipos es O(T · E).
- **Exactitud**: con `float`, `3 · (2/9)` y `2 · (1/3)` pueden no empatar y el desempate por nombre se vuelve aleatorio. Con
  enteros escalados (`mcm`) no hay `Fraction` en el bucle caliente: es la opción más rápida.

Propiedades de DRF que conviene saber contar en una entrevista: **sharing incentive** (cada equipo recibe al menos lo que
tendría con su 1/n de cada recurso), **strategy-proofness** (mentir sobre la demanda no compensa), **envy-freeness** y
**Pareto-eficiencia**. Errores típicos: comparar por cuota en un recurso fijo (GPU) en vez de por la dominante; recalcular
la cuota recorriendo todas las tareas; olvidar a los equipos con 0 tareas en el resultado; no quitar de la cola a quien llega a
`max_tasks`.

Variantes: ¿y si los equipos terminan tareas? (al liberar, su cuota baja: actualiza la entrada en la cola, o usa *lazy
deletion*); ¿cómo se relaciona con Kueue? (fair sharing con pesos en una cohorte decide quién toma prestada cuota libre y a
quién se le quita primero cuando su dueño la reclama: la ClusterQueue con mayor cuota dominante por encima de su nominal).
