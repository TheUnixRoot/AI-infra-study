# p26 · Token Bucket y Sliding Window Rate Limiter (thread-safe)

## Hint 1
Para el cubo de fichas no necesitas ningún hilo ni temporizador que «rellene» el cubo: el estado entero es
*«cuántas fichas había en el último instante en que miré»*. Cuando alguien pregunta, calcula cuánto tiempo ha pasado y
cuántas fichas se habrían recargado **desde entonces**. Para la ventana deslizante, piensa qué información necesitas
guardar por cliente para saber *«¿cuántas de mis peticiones admitidas siguen dentro de los últimos `window` segundos?»*
y en qué extremo de esa estructura caducan las más viejas. En ambos casos, ¿qué pasa si dos hilos entran a la vez?

## Hint 2
- **TokenBucket:** guarda `(fichas, última_marca)`. En cada llamada: `fichas = min(capacity, fichas + (ahora - marca) * rate)`,
  avanza la marca **solo si el tiempo avanzó** (así un reloj que retrocede no recarga dos veces) y compara con lo pedido.
  `retry_after` es `(pedidas - fichas) / rate` (o `0.0`). Todo el ciclo *recargar -> comprobar -> consumir* va dentro de **un
  mismo `Lock`**: si lo parcheas por partes, dos hilos pueden ver `fichas >= 1` a la vez y ambos consumirla.
- **SlidingWindowLimiter:** un `dict[clave, deque[timestamp]]` con los instantes de las peticiones **admitidas**. Los más viejos
  están a la izquierda (`popleft` mientras `ahora - ts >= window`), así que cada timestamp entra y sale una vez: **O(1) amortizado**.
  Un único `Lock` global alcanza para el ejercicio. Para no filtrar memoria, barre las claves cuya **última** marca ya caducó,
  pero **como mucho una vez por ventana** (si barres en cada petición pasas de O(1) a O(claves)).

## Solución
**TokenBucket.** Estado `(fichas, marca)`, recarga perezosa y `min(capacity, …)`. Un reloj que retrocede se ignora (la marca solo
avanza). `try_acquire` nunca consume si no puede; `retry_after` es el déficit dividido por `rate`. Tiempo y memoria **O(1)**.
Una petición con `tokens > capacity` jamás podría atenderse: es un error de uso (`ValueError`), no un `False` que invite a reintentar para siempre.

**SlidingWindowLimiter.** *Sliding window log*: `deque` de timestamps admitidos por clave; se caducan los que cumplen
`ahora - ts >= window` (el borde exacto cuenta como caducado); las rechazadas **no** se registran. Memoria **O(limit)** por clave activa.
Limpieza: cada `window` segundos se recorren las claves y se borran las que tienen `ahora - deque[-1] >= window` (si la última marca caducó,
todas lo hicieron). Cada clave sobrevive como mucho unas dos ventanas tras su última petición, y el barrido se amortiza contra las peticiones
que lo provocan. Todo bajo un `threading.Lock`; el reloj se lee **dentro** de la sección crítica para que los timestamps de cada
`deque` queden ordenados aunque varios hilos compitan, y además se hace monótono con `max()`.

Errores típicos:
- Recargar con un temporizador/hilo de fondo (carreras, deriva y un hilo por limitador) en vez de calcularlo al consultar.
- Redondear o hacer `int(elapsed * rate)`: se pierde la recarga fraccional y el límite real queda por debajo del nominal.
- `last = now` aunque el reloj haya retrocedido: el mismo intervalo se recarga dos veces. Con `time.time()` (que salta por NTP) en vez de `time.monotonic()` pasa de verdad.
- Registrar las peticiones rechazadas en la ventana: el cliente «se castiga a sí mismo» y nunca sale del límite.
- `<` en vez de `<=` en el borde, o filtrar con una lista (`[t for t in ts if …]`) en cada petición: O(limit) por llamada.
- Comprobar y consumir en dos secciones críticas distintas, o un `Lock` por objeto sin proteger el `dict` compartido.
- Barrer **todas** las claves en cada `allow`, o no barrerlas nunca (fuga con claves efímeras: IPs, API keys de un solo uso).

Variantes de entrevista y trade-offs:
- **Token bucket vs leaky bucket vs ventana:** el token bucket permite ráfagas controladas (`capacity`) con tasa media `rate`;
  el *leaky bucket* (`limit_req` de nginx) suaviza la salida a ritmo constante; el *log* de timestamps es exacto pero cuesta O(limit) de
  memoria por clave; el *fixed window counter* es O(1) pero admite hasta `2×limit` en el cambio de ventana; el *sliding window counter*
  (media ponderada de dos ventanas) es O(1) y aproximado.
- **¿Y miles de hilos y millones de claves?** Un lock global se convierte en cuello de botella: **sharding** por `hash(clave) % N` con un lock
  por shard, o un lock por clave más un mapa concurrente. En CPython el GIL no sustituye al lock: `len(dq) < limit` seguido de `append` no es atómico.
- **¿Y distribuido (N réplicas del gateway)?** Estado compartido en Redis con un script Lua (atomicidad) o `INCR` + `EXPIRE`;
  o límites **locales** (como `local_rate_limit` de Envoy) con cuota = límite global / N y re-balanceo; hay que decidir qué hacer si Redis cae
  (*fail-open* o *fail-closed*) y asumir el sesgo de reloj entre nodos (usa el reloj del servidor de Redis, no el de cada réplica).
- **¿Y limitar por tokens de LLM en vez de por petición?** Es exactamente `try_acquire(tokens=n)`; si no sabes el coste de antemano, cobra una
  estimación al entrar y reconcilia al terminar (devolviendo o cargando la diferencia). `retry_after` es lo que devuelves en la cabecera `Retry-After` de un HTTP 429.
- **¿Y una cuota con prioridades (tenants de pago vs gratis)?** Un bucket por clase, o *weighted fair queueing* en vez de rechazar.
