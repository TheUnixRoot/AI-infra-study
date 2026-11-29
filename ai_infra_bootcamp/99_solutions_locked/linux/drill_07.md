# Drill 07 · 502 y 504 intermitentes detrás de nginx

## Hint 1
502 y 504 no son "el mismo error con distinto número": uno significa que el proxy **no consiguió una respuesta válida** del upstream
y el otro que **se cansó de esperar**. El log de errores de nginx dice exactamente cuál y por qué. Y "solo bajo carga" apunta a
algo con capacidad limitada.

## Hint 2
`grep -E 'refused|timed out' /var/log/nginx/error.log | sort | uniq -c`: verás `connect() failed (111: Connection refused)` hacia un
puerto, `upstream timed out (110) while reading response header` y, bajo carga, `... while connecting`. Compara la configuración
`upstream` con `ss -ltn` en el backend (¿cuántos puertos escuchan? ¿qué backlog tiene el socket?). Mide `/api/report` con `curl -w`.

## Solución
**Diagnóstico:**
```bash
# proxy
grep -c 'Connection refused' /var/log/nginx/error.log      # -> backend:8001 no existe  => 502
grep -c 'while reading response header' /var/log/nginx/error.log   # proxy_read_timeout 1s < 1,5 s => 504
# backend
ss -ltn        # LISTEN ... :8000, Send-Q 4 (backlog) ; bajo carga Recv-Q llega al tope
nstat -az TcpExtListenOverflows TcpExtListenDrops          # suben con la carga
```
En un socket en `LISTEN`, `ss` muestra en `Recv-Q` la cola de conexiones pendientes de `accept()` y en `Send-Q` el backlog máximo
(el kernel rellena así `inet_diag` para sockets en escucha: ver `tcp_diag_get_info` en `net/ipv4/tcp_diag.c`).

**Causas raíz (tres):**
1. **502:** `upstream` incluye `backend:8001`, que no existe; con `proxy_next_upstream off` cada petición que el *round-robin* manda
   allí falla (nginx lo marca como caído durante `fail_timeout`, de ahí lo intermitente).
2. **504:** `proxy_read_timeout 1s` menor que la latencia legítima de `/api/report` (~1,5 s).
3. **Solo bajo carga:** el backend atiende **de una en una** (`HTTPServer` sin hilos) con `listen` backlog 4: la cola se llena, los SYN
   se descartan y nginx da timeout al conectar (504) o error (502).

**Arreglo** (`fixes/drill_07/`): quitar el upstream inexistente; `proxy_read_timeout` por encima del p99 legítimo con margen
(`proxy_connect_timeout` corto pero > 1 RTT con reintento SYN); backend concurrente (`ThreadingHTTPServer`, o más *workers* en gunicorn/uvicorn)
y backlog acorde (`request_queue_size`, limitado por `net.core.somaxconn`). `nginx -t && nginx -s reload` para aplicar sin cortar tráfico.

**En la entrevista:** 502 vs 504 vs 499; cómo leer el error log de nginx; backlog de `listen` y `somaxconn`; por qué los *timeouts*
deben derivarse de los SLO/p99 y no copiarse; reintentos solo para métodos idempotentes.
Fuentes: [ngx_http_proxy_module](https://nginx.org/en/docs/http/ngx_http_proxy_module.html) (`proxy_read_timeout`, `proxy_next_upstream`),
[ngx_http_upstream_module](https://nginx.org/en/docs/http/ngx_http_upstream_module.html) (`max_fails`, `fail_timeout`),
[`listen(2)`](https://man7.org/linux/man-pages/man2/listen.2.html), [ip-sysctl (`somaxconn`)](https://docs.kernel.org/networking/ip-sysctl.html).
