# p28 · Consistent Hashing Ring con nodos virtuales

## Hint 1
Con `hash(clave) % N` el dueño depende de `N`: al cambiar `N` casi todo se reasigna. Para que solo se muevan las claves
«de alrededor» de un cambio, el dueño no puede calcularse con una división, sino con una **posición fija** de nodos y claves en un
mismo espacio circular. ¿Cómo eliges «el siguiente nodo» a partir de la posición de una clave, y cómo evitas que con pocos nodos
unos tengan arcos enormes y otros diminutos?

## Hint 2
Coloca cada nodo en el anillo `[0, 2^64)` **muchas veces** (nodos virtuales, `name#i`) con un hash estable (SHA-256 de `hashlib`;
nunca `hash()`). Mantén los puntos en una lista **ordenada** (con un array paralelo de dueños). Para consultar: `bisect_left` sobre las posiciones
con `pos(key)` y, si te sales por el final, vuelves al índice 0. `get_nodes` es seguir andando desde ese índice saltándote los dueños ya vistos.
El peso es simplemente `vnodes * weight` puntos. El invariante clave: añadir o quitar un nodo solo toca **sus** puntos, así que solo cambian las claves cuyo
«siguiente punto» era o pasa a ser uno suyo.

## Solución
`positions[i]` (ordenadas) y `owners[i]` son dos listas paralelas. `add_node` inserta `vnodes*weight` puntos con `bisect.bisect_left` +
`insert`; `remove_node` recalcula las mismas etiquetas `name#i`, localiza cada punto con `bisect_left` y lo borra. `get_node` es una búsqueda binaria
**O(log(N·V))** + wrap-around; `get_nodes(key, n)` recorre como mucho el anillo entero (en la práctica unos pocos puntos, porque con `V` grande los nodos se
mezclan enseguida). Las altas/bajas hacen O(V) inserciones/borrados de una lista ordenada: **O(V log(N·V))** comparaciones (y algo de `memmove`).

Por qué funciona: al **añadir** un nodo, sus puntos solo «roban» los arcos que terminan en ellos (a los vecinos antiguos), así que se mueve en media `1/(N+1)` de las claves y
**todas hacia el nodo nuevo**. Al **quitar** un nodo, sus arcos pasan al siguiente punto en sentido horario, que con nodos virtuales pertenece a nodos *distintos*, de modo que su carga se
reparte entre todos los demás (y no se la come un solo vecino, que se desbordaría). La desviación típica del reparto baja como `1/sqrt(V)`: con `V≈100` ronda el 10-15 %.
Si cae un primario, el nuevo dueño de sus claves es exactamente la segunda réplica de `get_nodes`: por eso `get_nodes` sirve para *failover* y replicación.

Errores típicos:
- Usar `hash(str)`: está **salado por proceso**; el resultado cambia entre ejecuciones y entre réplicas del router (el test lo detecta porque comprueba la definición exacta con SHA-256).
- Un hash de poca entropía o mala dispersión (p. ej. `sum(ord(c))` o la longitud de la clave): reparto horrible aunque haya muchos nodos virtuales.
- Olvidar el *wrap-around* (índice `== len`) o usar `bisect_right` (una clave exactamente sobre un punto se asigna al siguiente nodo).
- Un solo punto por nodo (o muy pocos): arcos muy desiguales; con 1 vnode la desviación pasa del 100 %.
- Reconstruir y reordenar todo el anillo en cada consulta, o recorrerlo linealmente: pierdes el O(log).
- En `remove_node`, buscar los puntos por valor sin tener en cuenta el dueño, o dejar puntos huérfanos que seguirían sirviendo a un nodo ya borrado.
- `get_nodes` que devuelve el mismo nodo varias veces (varios vnodes consecutivos de un mismo nodo) en lugar de nodos **distintos**.

Variantes de entrevista y trade-offs:
- **¿Y si las N réplicas son heterogéneas?** Pesos proporcionales a la capacidad (aquí `weight`: una H100 con el doble de VRAM libre = peso 2; mide *capacidad útil de KV-cache*, no solo FLOPs).
  Cuidado: el peso cambia `vnodes*weight`, y con pesos muy dispares conviene más `vnodes` para que el reparto siga siendo fino.
- **¿Y una réplica caliente (un prefijo viral, un tenant enorme)?** El hash consistente equilibra *claves*, no *carga*. *Consistent Hashing with Bounded Loads* limita la carga de cada nodo
  a `c × media` y desborda al siguiente nodo del anillo; o *hot-key splitting* (añadir un sufijo aleatorio para repartir un prefijo entre `k` réplicas, perdiendo parte del prefix cache), o enrutar por carga
  (*power of two choices*) cuando no hay afinidad que proteger.
- **¿Y distribuido (varios routers)?** Todos deben ver la misma membresía y la misma función de posición (de ahí el hash estable y determinista); la membresía llega de un servicio de descubrimiento
  (etcd/Consul/EndpointSlices) y durante los cambios los routers pueden discrepar un rato: acepta fallos de caché transitorios, nunca de corrección. Alternativas: *rendezvous (HRW) hashing* (sin estructura, O(N) por consulta, muy simple) o *jump consistent hash* (sin memoria, pero solo permite añadir/quitar al final).
- **¿Qué ocurre con los datos/cachés de la réplica que cae?** Con prefix cache solo pierdes calor (se recalcula); con estado real (sesiones, shards de KV) hay que replicar en los `get_nodes(key, k)` siguientes.
- **¿Y las altas masivas (autoscaling de 10 réplicas a la vez)?** Añade los nodos de uno en uno con *warm-up* (peso creciente) para no mover el 50 % de las cachés de golpe.
