# 🔒 Soluciones del laboratorio de plataforma ML self-service (B5.6)

No abrir antes de intentarlo: mismo protocolo que el Coding Gym (3 intentos fallidos → pistas de
[`LAB_EXERCISES.md`](../../../b5_6_ml_platform_lab/LAB_EXERCISES.md), 5 → esta carpeta). Ver el
[README de la carpeta superior](../README.md).

| Fichero | Sustituye a (en `b5_6_ml_platform_lab/`) | Ejercicio |
| :--- | :--- | :---: |
| `mlp/store.py` | `platform/mlp/store.py` (`submit`, `cancel`) | 1 y 2 |
| `mlp/failures.py` | `platform/mlp/failures.py` (`classify_exit`, `retry_decision`) | 3 |
| `training/ckpt.py` | `training/ckpt.py` (`save_checkpoint`, `load_checkpoint`) | 4 |
| `mlp/kuberay.py` | `platform/mlp/kuberay.py` (`kueue_fields`) | 6 |

El ejercicio 5 (Ray Train) no tiene plantilla con `TODO`: el código de `ray/train_ray.py` ya está completo y el
ejercicio consiste en ejecutarlo y razonar sobre `FailureConfig`.

## Cómo se carga la solución

Con `MLP_TARGET=solutions`, `platform/mlp/__init__.py` antepone `mlp/` de esta carpeta al `__path__` del paquete: los
módulos que existen aquí sustituyen a los de la plantilla y el resto (`spec`, `quota`, `executors`, `controller`, `app`)
se siguen cargando del laboratorio. `training/train_ddp.py` hace lo mismo con `training/ckpt.py`. Si mueves las
carpetas, define `MLP_SOLUTIONS_DIR` con la ruta de esta carpeta.

Auditoría (desde `b5_6_ml_platform_lab/`):

```bash
MLP_TARGET=solutions python -m unittest discover -s tests -v     # 60 tests en verde (incluye el e2e DDP real)
python -m unittest discover -s tests -v                          # tu plantilla: fallan solo los TODO
./run.sh --smoke-test                                            # las dos cosas, en paralelo, + artefacto
```

## Ideas clave y errores típicos

**1 · Submit idempotente.** La clave se acota por tenant (`(tenant, key)`), se compara la huella del spec canónico (no el
`dict`, cuyo orden de claves cambia) y la consulta + alta van bajo el **mismo lock**: si no, dos reintentos concurrentes
crean dos jobs (lo comprueba `test_concurrent_retries_create_one_job`). La repetición devuelve el job en su estado actual,
aunque ya haya terminado. Variante de entrevista: persistir `clave → (hash, job_id)` con una restricción única en la base
de datos, o derivar `metadata.name` del CRD de la clave para que Kubernetes rechace el duplicado.

**2 · Cancelación en dos fases.** `RUNNING → CANCELLING`, no `CANCELLED`: la cuota se libera cuando los procesos han
parado (`Platform._on_exit`), no cuando el usuario pulsa cancelar. `store.cancel` devuelve también el estado previo para
que el controlador sepa si debe parar procesos (`RUNNING`) o liberar una cuota ya reservada (`ADMITTED`). Cancelar es
idempotente: en `CANCELLING` o en un terminal no hace nada. Error típico: marcar `CANCELLED` en el acto y relanzar otro
job sobre GPUs que aún están ocupadas.

**3 · Clasificación de fallos.** El `reason` del orquestador manda sobre el código de salida (`OOMKilled` con exit 137
es del usuario, aunque 137 = SIGKILL). Popen devuelve `-N` para la señal N; un shell o un contenedor, `128 + N`. La
expropiación no gasta reintentos; el fallo de usuario no se reintenta. Variante: límite global de reintentos de sistema o
un `deadline` para no ciclar sin fin sobre nodos malos.

**4 · Checkpoint atómico.** Temporal en el **mismo directorio** (`os.replace` puede fallar entre sistemas de ficheros
distintos, según la doc de Python; en POSIX el renombrado es atómico),
`flush` + `fsync` antes de renombrar, `weights_only=True` al cargar. Solo el rank 0 escribe; todos cargan; `barrier`
después de guardar. La reanudación es determinista porque los datos de cada paso dependen solo de (paso, rank,
world_size) y el optimizador (momentum) va en el checkpoint: `./run.sh --full` comprueba que las pérdidas paso a paso de
la ejecución con fallo son idénticas a las de una ejecución limpia.

**6 · RayJob para Kueue.** Etiquetas `kueue.x-k8s.io/queue-name` y `kueue.x-k8s.io/priority-class`; `suspend: true`
(KubeRay exige entonces `shutdownAfterJobFinishes: true`), `ttlSecondsAfterFinished` (solo válido con
`shutdownAfterJobFinishes: true`) y `backoffLimit: 0` (los reintentos los decide la plataforma). Sin `clusterSelector`:
Kueue no admite RayJobs sobre un RayCluster existente.
