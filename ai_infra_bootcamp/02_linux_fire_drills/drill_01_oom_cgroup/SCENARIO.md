# 01 · El worker que se reinicia sin decir nada

**Ticket (on-call, P2):** «El dashboard del servicio `enricher` muestra que el contador de jobs procesados **vuelve a 0 cada pocos
segundos/minutos** y el equipo de datos dice que **se pierden jobs**. En los logs de la aplicación no hay ni un error.
Nadie ha tocado el despliegue esta semana.»

- Servicio: worker Python que consume jobs de `/var/spool/jobs` y expone métricas en `http://127.0.0.1:18101/stats`.
- Contenedor: `drill01-app` (`./drill.sh shell 01`). Código editable en `/opt/app` (= `.work/drill_01_oom_cgroup/app/` en el host).
- Para recargar el worker tras editarlo: `kill "$(cat /run/drill-app.pid)"` dentro del contenedor, o `./drill.sh reload 01` desde el host
  (un supervisor lo relanza en ~1 s).
- Tiempo objetivo: **25 min**. Sin IA. Documentación permitida: `man`, docs del kernel y de Docker.

## Qué se considera arreglado

1. El worker procesa una ráfaga de 400 jobs **sin reiniciarse** (mismo PID de principio a fin).
2. No hay muertes inesperadas de procesos durante la ráfaga.
3. El límite de memoria del contenedor **sigue siendo el mismo**: arregla la causa, no el síntoma.

## Para el post-mortem

¿Qué señal te habría avisado antes que el contador del dashboard? ¿Cómo lo detectarías en una flota de 1.000 nodos?
