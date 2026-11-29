# 06 · Zombis y despliegues que tardan 10 s en parar

**Ticket (plataforma, P3 → P2):** «Cada despliegue de `probe-agent` tarda **10 s por réplica en parar** (el rolling update de 200
réplicas se eterniza). Además, `ps` dentro del contenedor muestra **cada vez más procesos `<defunct>`**, y tras un rato el agente
empieza a fallar con errores al crear procesos.»

- Servicio: `http://127.0.0.1:18106/health` · contenedor `drill06-app` (`./drill.sh shell 06`). Código en `/opt/app`,
  definición del contenedor en `.work/drill_06_zombie_and_signals/compose.yml` (puedes editar ambos).
- Este servicio **no** usa el supervisor de los otros drills: tras editar, aplica con `./drill.sh restart 06`.
- Tiempo objetivo: **20 min**. Sin IA. Herramientas: `ps -eo pid,ppid,stat,cmd`, `/proc/1/status` (`SigCgt`, `SigIgn`), `docker stop`, `man 7 signal`, `man 2 wait`.

## Qué se considera arreglado

1. Tras un rato funcionando **no hay procesos `<defunct>`**.
2. `docker stop` del contenedor termina en **menos de 3 s** (parada limpia, no por `SIGKILL`).
3. El servicio sigue respondiendo en `/health`.

## Para el post-mortem

¿Por qué el mismo programa sí se para con Ctrl+C fuera de un contenedor? ¿Qué arreglas con un *init* (`tini`, `--init`) y qué **no**?
