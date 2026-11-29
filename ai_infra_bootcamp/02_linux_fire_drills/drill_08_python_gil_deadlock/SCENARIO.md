# 08 · Se cuelga bajo carga… al 0 % de CPU

**Ticket (on-call, P1):** «`accounts-api` va perfecta en staging, pero en producción, **en cuanto llega un pico**, `/api/*` deja de
responder **para siempre** (hay que reiniciar). La CPU está al **0 %**, la memoria estable y `/health` sigue respondiendo, así que el
balanceador no lo saca de rotación.»

- Servicio: `http://127.0.0.1:18108/api/profile?uid=N`, `/api/transfer`, `/api/audit` y `/health` · contenedor `drill08-app`
  (`./drill.sh shell 08`), código en `/opt/app`. Recarga: `./drill.sh reload 08`.
- Herramientas: `py-spy dump --pid <pid>`, `kill -USR1 <pid>` (el servicio vuelca la pila de **todos** sus hilos en
  `/var/log/drill/stacks.log`), `/proc/<pid>/task/*/stat`, `top -H`.
- Tiempo objetivo: **30 min**. Sin IA. Documentación permitida: docs de Python (`concurrent.futures`, `threading`, `faulthandler`).

## Qué se considera arreglado

1. Un pico de **60 peticiones concurrentes** (mezcla de los tres endpoints) termina entero en menos de 10 s, **dos veces seguidas**.
2. El número de hilos del pool **no se ha subido** (más hilos solo mueve el umbral del pico que lo dispara).

## Para el post-mortem

Hay **dos** bugs distintos con el mismo síntoma. ¿Cuáles son las cuatro condiciones de Coffman y cuál rompe cada arreglo?
¿Por qué un healthcheck que no toca la ruta crítica es peligroso?
