# Drill 08 · Se cuelga bajo carga… al 0 % de CPU

## Hint 1
0 % de CPU y nada responde: todos los hilos que importan están **esperando**. La pregunta es *a qué* espera cada uno. No adivines
leyendo código: pide al proceso una foto de las pilas de todos sus hilos durante el cuelgue.

## Hint 2
Provoca el cuelgue (unas decenas de peticiones a la vez) y haz `kill -USR1 <pid>` o `py-spy dump --pid <pid>`. Agrupa los hilos por
dónde están parados: unos esperan un `Future` desde **dentro** del propio pool; otros esperan un `Lock` que tiene un hilo que espera el
otro `Lock`. Son **dos** bugs.

## Solución
**Diagnóstico:**
```bash
pid=$(cat /run/drill-app.pid)
# desde el host: for i in $(seq 40); do curl -s "localhost:18108/api/profile?uid=$i" & curl -s localhost:18108/api/transfer & curl -s localhost:18108/api/audit & done
kill -USR1 $pid && tail -n 80 /var/log/drill/stacks.log
py-spy dump --pid $pid
```
- 4 hilos `io_*` en `fetch_profile` → `IO_POOL.submit(fetch_avatar).result()` → `Future.result()` (`threading.Condition.wait`):
  **inanición del pool**. Cada `fetch_profile` ocupa un hilo del pool y espera una subtarea que está en la cola **del mismo pool**;
  con 4 peticiones simultáneas no queda nadie para ejecutar las subtareas. La documentación de `concurrent.futures` avisa
  expresamente de este interbloqueo.
- Hilos HTTP en `transfer` (tiene `ledger_lock`, espera `audit_lock`) y en `audit_snapshot` (tiene `audit_lock`, espera `ledger_lock`):
  **espera circular** por orden de adquisición inverso.

**Arreglo** (`fixes/drill_08/app/app.py`):
1. No esperar futuros del mismo pool desde una tarea del pool: lanzar ambas llamadas desde el hilo de la petición (o pools separados
   por nivel, o `asyncio.gather`).
2. Orden global de cerrojos (siempre `ledger → audit`), o un único cerrojo, o `acquire(timeout=...)` con reintento.

Subir `max_workers` solo mueve el umbral del pico. Las 4 **condiciones de Coffman**: exclusión mutua, retención y espera, no
expropiación y espera circular; el arreglo 2 rompe la espera circular, el 1 rompe "retención y espera" sobre los hilos del pool.

**En la entrevista:** cómo obtener pilas de un proceso vivo sin reiniciarlo (`faulthandler`, `py-spy`, `jstack`, `gdb`), por qué un
`/health` que no ejercita la ruta crítica es peligroso (añade un *deep health check* o un *watchdog* de latencia), y timeouts en todas
las esperas.
Fuentes: [concurrent.futures · ThreadPoolExecutor (deadlocks)](https://docs.python.org/3/library/concurrent.futures.html#threadpoolexecutor),
[faulthandler](https://docs.python.org/3/library/faulthandler.html), [py-spy](https://github.com/benfred/py-spy).
