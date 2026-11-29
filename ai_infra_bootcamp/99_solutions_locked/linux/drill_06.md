# Drill 06 · Zombis y despliegues que tardan 10 s en parar

## Hint 1
Dos síntomas, dos preguntas: ¿quién debería "recoger" a un proceso hijo que ha terminado? ¿Y qué tiene de especial el proceso con
PID 1 de un *namespace* cuando recibe una señal para la que no ha instalado manejador?

## Hint 2
`ps -eo pid,ppid,stat,cmd`: los `<defunct>` (estado `Z`) cuelgan del PID 1 (el propio agente). `grep -E 'SigCgt|SigIgn' /proc/1/status`:
el bit de `SIGTERM` (15) no está en `SigCgt`. `docker stop` envía `SIGTERM`, espera el *grace period* (10 s) y después `SIGKILL`
(exit 137). Lee `pid_namespaces(7)` sobre las señales al *init* del namespace.

## Solución
**Diagnóstico:**
```bash
ps -eo pid,ppid,stat,cmd | awk '$3 ~ /Z/' | wc -l    # crece ~2 por segundo
grep -E 'SigCgt|SigIgn' /proc/1/status                 # SIGTERM no capturada
time docker stop drill06-app                           # ~10 s ; docker inspect -> ExitCode 137
```
**Causas raíz (dos):**
1. **Zombis:** la sonda se lanza con `os.spawnlp(P_NOWAIT, ...)` y nadie llama a `waitpid()`: cada hijo terminado queda como zombi
   ocupando una entrada en la tabla de procesos hasta llegar a `pids_limit` (y entonces `fork` falla con `EAGAIN`).
2. **Parada lenta:** el agente es el **PID 1** del contenedor. El kernel no entrega al *init* de un namespace las señales cuya acción por
   defecto sea terminar si no ha instalado manejador: `SIGTERM` se ignora y Docker acaba matándolo con `SIGKILL` tras 10 s (sin parada
   limpia: conexiones cortadas, trabajo a medias).

**Arreglo** (`fixes/drill_06/app/agent.py`): `subprocess.run` (espera al hijo) y un manejador de `SIGTERM` que para el servidor
ordenadamente. **`init: true` (tini/docker-init) solo arregla la mitad:** reenvía señales y recoge a los procesos *huérfanos* que se le
reasignan, pero los hijos **directos** que tu proceso no espera siguen siendo zombis suyos. En Kubernetes es lo mismo con
`terminationGracePeriodSeconds` (por defecto 30 s) y `preStop`.

**En la entrevista:** ciclo de vida de un proceso (`fork` → `exit` → zombi → `wait`), reparenting de huérfanos a PID 1, semántica de
señales de PID 1, y por qué un rolling update de 200 réplicas × 10 s es un problema de producto.
Fuentes: [`pid_namespaces(7)`](https://man7.org/linux/man-pages/man7/pid_namespaces.7.html), [`wait(2)`](https://man7.org/linux/man-pages/man2/wait.2.html),
[`docker container stop`](https://docs.docker.com/reference/cli/docker/container/stop/), [`docker run --init`](https://docs.docker.com/reference/cli/docker/container/run/#init).
