# 07 · 502 y 504 intermitentes detrás de nginx

**Ticket (on-call, P1):** «Desde la migración de ayer, la API detrás del proxy devuelve **502 y 504 intermitentes** (entre un 20 % y un
50 % de las peticiones según la hora). Con una sola petición a mano casi siempre funciona; **bajo carga se dispara**. El equipo de la
API dice que su servicio "no ve errores".»

- Proxy nginx: `http://127.0.0.1:18107/api/fast` y `/api/report` (informe lento por diseño, ~1,5 s) · contenedor `drill07-proxy`
  (`./drill.sh shell 07 proxy`), configuración en `/opt/proxy/nginx.conf`. Aplicar cambios: `nginx -t && nginx -s reload`.
- Backend: contenedor `drill07-backend` (`./drill.sh shell 07 backend`), código en `/opt/backend`. Recarga: `./drill.sh reload 07 backend`.
- Tiempo objetivo: **30 min**. Sin IA. Herramientas: logs de nginx (`/var/log/nginx/`), `curl -v`, `ss -ltn`, `ss -tan`, `nstat`, docs de nginx.

## Qué se considera arreglado

1. **300 peticiones** con 20 clientes concurrentes (mezcla de `/api/fast` y `/api/report`): **0 errores**.
2. El tráfico sigue pasando por nginx y `/api/report` sigue haciendo su trabajo (no vale quitar la espera del informe).

## Para el post-mortem

Distingue en tu explicación **502 vs 504** y qué línea del log de errores de nginx corresponde a cada causa.
¿Qué significan `Recv-Q`/`Send-Q` de `ss -ltn` en un socket en escucha?
