# Drill 04 · Colgado al 100 % de CPU

## Hint 1
100 % de CPU sin tráfico significa que algún hilo está **ocupado sin hacer trabajo útil**. Antes de leer código, pregúntale al sistema
qué está haciendo ese hilo: ¿qué llamadas al sistema repite? ¿En qué línea de Python está?

## Hint 2
`top -H -p <pid>` te da el hilo caliente; `strace -f -p <pid>` muestra la misma llamada `stat`/`newfstatat` sobre un fichero una y otra
vez; `py-spy dump --pid <pid>` te da la línea exacta. Mira el contenido de ese fichero: ¿existe el proceso cuyo PID contiene?

## Solución
**Diagnóstico:**
```bash
pid=$(cat /run/drill-app.pid)
top -H -p $pid                               # un hilo al 100 %
strace -f -p $pid 2>&1 | head                # newfstatat(AT_FDCWD, "/var/lib/reports/report.lock", ...) = 0  (en bucle)
py-spy dump --pid $pid                        # acquire_lock (service.py) <- build_report <- do_GET
cat /var/lib/reports/report.lock              # 4242
kill -0 4242 || echo "ese proceso no existe"  # cerrojo huérfano del apagado
```
**Causa raíz:** el "cerrojo" es **la existencia de un fichero** y la espera es un **bucle activo** (`while os.path.exists(...): pass`).
El apagado abrupto dejó el fichero (con el PID de un proceso muerto) en un directorio persistente: nadie lo borra nunca, `/report`
espera para siempre y cada petición añade otro hilo girando (por eso `/health` también se ralentiza: compiten por el GIL).

**Mitigación:** `rm /var/lib/reports/report.lock` (y reiniciar para matar los hilos que giran).
**Arreglo permanente** (`fixes/drill_04/app/service.py`): `fcntl.flock` sobre el fichero. La espera bloquea en el kernel (0 % de CPU) y
el **kernel libera el cerrojo si el proceso muere**: un fichero huérfano ya no bloquea nada. Alternativas aceptables: comprobar que el
PID del fichero sigue vivo (`os.kill(pid, 0)`) con espera con *backoff* y *timeout*; en sistemas distribuidos, *leases* con caducidad.

**En la entrevista:** `top` te dice *quién*, `strace` *qué pide al kernel*, `py-spy`/`/proc/<pid>/stack` *dónde está*. Busy-wait vs
espera bloqueante; *advisory locks* (`flock`/`fcntl`) y por qué sobreviven bien a los crashes.
Fuentes: [`flock(2)`](https://man7.org/linux/man-pages/man2/flock.2.html), [`strace(1)`](https://man7.org/linux/man-pages/man1/strace.1.html),
[py-spy](https://github.com/benfred/py-spy).
