# Drill 01 · El worker que se reinicia sin decir nada

## Hint 1
Si un proceso desaparece sin escribir nada en su log, otro lo ha matado. ¿Quién guarda el código de salida de un proceso que muere,
y qué significa un código de salida mayor que 128? ¿Hay límites de recursos aplicados a este contenedor?

## Hint 2
Mira el log del supervisor (`/var/log/drill/supervisor.log`): `exit=137` = 128 + 9 (`SIGKILL`). En cgroup v2, el contador
`oom_kill` de `/sys/fs/cgroup/memory.events` sube cada vez que el OOM killer del cgroup mata algo; compáralo con `memory.max` y
`memory.current`. Luego busca en el código qué estructura crece con cada job y nunca se vacía.

## Solución
**Diagnóstico (comandos):**
```bash
tail /var/log/drill/supervisor.log                 # "el proceso terminó (exit=137)" cada ~40 s
cat /sys/fs/cgroup/memory.max                      # 100663296 (96 MiB)
cat /sys/fs/cgroup/memory.events                   # oom_kill N (sube)
watch -n1 'ps -o pid,rss,cmd -C python'            # el RSS del worker crece ~0,5 MB por job
```
`dmesg` dentro de un contenedor sin privilegios suele estar denegado; en el host verías `Memory cgroup out of memory: Killed process ...`.
`docker inspect` no marca `OOMKilled: true` porque el proceso muerto **no es el PID 1** del contenedor (es un hijo del supervisor):
por eso "no hay errores" y el contenedor sigue `Up`.

**Causa raíz:** `_processed_jobs` (un `dict` de deduplicación) guarda el **resultado completo** de cada job (512 KB de features) y
nunca se purga → fuga de memoria → el cgroup llega a `memory.max` → OOM kill → el supervisor relanza → el contador vuelve a 0 y se
pierden los jobs en curso.

**Mitigación vs arreglo:** subir `mem_limit` solo alarga el intervalo entre muertes. Arreglo permanente (`fixes/drill_01/app/worker.py`):
guardar solo los IDs (no el resultado) en un **LRU acotado** (`OrderedDict` + `popitem(last=False)`); en producción, la deduplicación
va a un almacén externo con TTL (Redis `SET NX EX`) para que sobreviva a reinicios y sea compartida entre réplicas.

**Detección temprana:** alertar por `oom_kill` del cgroup (cAdvisor/`container_oom_events_total` en Kubernetes, `kube_pod_container_status_last_terminated_reason="OOMKilled"`
cuando muere el contenedor), por reinicios (`restartCount`) y por tendencia de memoria (`memory.current` creciendo linealmente con el
throughput = fuga).

**Cómo contarlo en la entrevista:** síntoma → "un proceso que muere sin log lo mata el kernel o el orquestador" → código 137 → cgroup
`memory.events` → perfil de memoria por job → fuga en una caché sin límite → arreglo acotado + alerta por OOM.
Fuentes: [cgroup v2 · memory interface files](https://docs.kernel.org/admin-guide/cgroup-v2.html#memory-interface-files),
[Docker · runtime options with memory](https://docs.docker.com/engine/containers/resource_constraints/#memory).
