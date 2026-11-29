# p27 · LRU Cache con TTL y métricas de hit-rate

## Hint 1
Hay dos relojes distintos: el de **recencia** (quién se usó hace más) y el de **caducidad** (quién caduca cuándo). Para expulsar en O(1)
necesitas poder (a) encontrar una clave por su valor y (b) mover esa clave al «final de la cola de uso» y sacar el principio, ambas
sin recorrer nada. Y para las caducadas: ¿de verdad hace falta mirar *todas* en cada operación, o basta con comprobar la que
tienes entre manos?

## Hint 2
Un `collections.OrderedDict` (o dict + lista doblemente enlazada) guarda `clave -> (valor, instante_de_caducidad)` en orden de uso:
`move_to_end(k)` en cada hit/put y `popitem(last=False)` para expulsar. La caducidad es **perezosa**: se comprueba
`ahora >= caducidad` solo en la entrada que toca `get`/`put`/`delete`/`in`, y `purge_expired` es la única operación O(n).
Los contadores son enteros que sumas en el sitio exacto donde una entrada desaparece (aplica la «regla única» del enunciado) y
`hit_rate` se calcula en `stats()`, no se almacena. Lee el reloj **una vez** al principio de cada operación y reutiliza ese `ahora`.

## Solución
Estructura: `OrderedDict[clave] = (valor, expires_at)`. `expires_at = ahora + ttl` (con `math.inf` cuando no caduca, así la
comparación `ahora >= expires_at` es siempre válida y no hay ramas especiales). Cada operación es O(1) medio: una búsqueda hash,
y como mucho un `move_to_end` o un `popitem`. `purge_expired` recorre la caché una vez: O(n).

- `get`: ausente -> miss; caducada -> se borra, `expirations += 1`, miss; viva -> `move_to_end`, hit. **No** se toca `expires_at`:
  si `get` refrescara el TTL, una clave muy leída nunca se actualizaría desde la fuente de verdad (datos obsoletos para siempre).
- `put`: valida el `ttl` **antes** de modificar nada; si existe, reemplaza valor + TTL y la mueve al final (si estaba caducada, cuenta una
  expiración); si es nueva y está llena, expulsa la LRU y la clasifica por su estado en ese instante: *expiration* si ya había
  caducado, *eviction* si estaba viva.
- `__contains__` es una consulta pura (`ahora < expires_at`): no mueve, no cuenta y no borra, así que se puede usar en *logs*/*asserts* sin falsear las métricas.
- `len` es `len(dict)`: incluye caducadas pendientes de retirar; es el precio de no tener un barrido en segundo plano (y de que sea O(1)).

Complejidad: **O(1)** por operación y **O(capacity)** de memoria.

Errores típicos:
- Llevar la recencia en una lista (`list.remove`, `pop(0)`): cada hit pasa a ser O(n).
- Refrescar el TTL en `get` (confundir *LRU* con *sliding expiration*), o no reiniciarlo en `put` sobre una clave existente.
- Comparar con `>` en vez de `>=`: en el instante exacto del TTL la entrada sigue «viva» un tick de más.
- `if cache.get(k):` para decidir si hay hit: un valor `None`/`0`/`""` válido se interpreta como miss. Usa un centinela o `in`.
- Contar el hit antes de comprobar la caducidad, o contar expiración sin el miss correspondiente.
- Llamar a `purge_expired()` en cada operación «para estar seguro»: convierte O(1) en O(n).
- `stats()` que devuelve el diccionario interno (el llamador lo muta) o `hit_rate` con `ZeroDivisionError` cuando no hay accesos.

Variantes de entrevista y trade-offs:
- **¿Y si necesito que las caducadas liberen memoria aunque nadie las lea?** La expiración perezosa deja basura hasta que algo la toca.
  Opciones: un hilo/tarea que llame a `purge_expired` periódicamente; un **min-heap** por caducidad (O(log n) por `put`, y se
  retira todo lo vencido sin recorrer la caché; hay que ignorar entradas obsoletas del heap al reinsertar); o una **rueda de tiempos** (*timing wheel*) con O(1).
- **¿Y thread-safe?** Un `Lock` alrededor de cada operación (`get` *muta* el orden, así que un `RLock`/`Lock` de lectura no basta);
  para alta contención, caché **particionada** en N shards por `hash(clave) % N` (cada shard con su capacidad y su lock).
- **¿Y evitar la estampida de cargas (*thundering herd*) cuando caduca una clave muy caliente?** *Single-flight*: el primer miss
  recalcula mientras los demás esperan su resultado; o `stale-while-revalidate` (servir el valor caducado una vez y refrescar en segundo plano), o TTL con *jitter* para que no caduquen todas a la vez.
- **¿Y si el coste de cada entrada es distinto?** (KV-cache, adaptadores LoRA, pesos de modelo.) La capacidad se mide en **bytes** o en bloques,
  no en número de entradas: expulsar hasta liberar espacio suficiente; y políticas como LFU/TinyLFU/ARC mejoran el hit-rate frente a LRU cuando hay escaneos largos.
- **¿Y distribuido?** Cada réplica con su caché local pierde hit-rate al multiplicar la memoria: enruta por **hash consistente** (ver p28) para que cada clave viva en una sola réplica.
