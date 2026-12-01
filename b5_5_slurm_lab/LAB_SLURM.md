# Lab Slurm · 5 ejercicios (≈ 2 h en total)

Todos se hacen desde el controlador: `docker exec -it slurm-ctld bash` (las salidas de los jobs quedan en `/shared/out/`).
Referencias: [`sbatch`](https://slurm.schedmd.com/sbatch.html), [`squeue`](https://slurm.schedmd.com/squeue.html),
[`scontrol`](https://slurm.schedmd.com/scontrol.html), [`sinfo`](https://slurm.schedmd.com/sinfo.html),
[GRES](https://slurm.schedmd.com/gres.html), [preemption](https://slurm.schedmd.com/preempt.html).

!!! note "Estado"
    El comportamiento descrito en «Qué observar» es el **esperado según la documentación de Slurm**: este lab no se ha podido
    ejecutar todavía en el PC de referencia (sin espacio en el disco de Docker). Anota lo que veas de verdad en tu post-mortem.

## 1. Inventario y primer job con GPUs (20 min)

```bash
sinfo -N -l                         # nodos, estado, CPUs
scontrol show node node1 | grep -i -E 'gres|state'
sbatch /jobs/hello_gpu.sbatch       # pide 2 de las 4 GPUs de un nodo
squeue -o '%.8i %.12j %.9P %.8T %.10M %R %b'
cat /shared/out/hello-gpu-*.out
for i in 1 2 3 4 5; do sbatch /jobs/hello_gpu.sbatch; done; squeue
```
**Qué observar:** qué valores de `CUDA_VISIBLE_DEVICES` y `SLURM_JOB_GPUS` recibe cada job; con 8 GPUs en total, a partir del
quinto job de 2 GPUs los siguientes quedan `PENDING` con razón `Resources`. **Éxito:** sabes explicar por qué un job está pendiente
leyendo `%R` en `squeue`.

## 2. Job arrays y dependencias (20 min)

```bash
A=$(sbatch --parsable /jobs/array_sweep.sbatch)                 # 8 tareas, máx. 3 a la vez (%3)
squeue -r -j "$A"                                                # -r: una línea por tarea
B=$(sbatch --parsable --dependency=afterok:"$A" /jobs/hello_gpu.sbatch)
scontrol show job "$B" | grep -E 'JobState|Dependency|Reason'
scancel "${A}_7"                                                 # cancela una tarea del array
```
**Qué observar:** nunca hay más de 3 tareas del array corriendo; el job `B` espera con razón `Dependency` y, si una tarea del
array falla o se cancela, `afterok` ya no se cumple (prueba `afterany`). **Éxito:** sabes cuándo usar `afterok`, `afterany` y
`singleton`, y cómo limitar la concurrencia de un barrido para no acaparar el clúster.

## 3. Particiones con prioridad y preemption (25 min)

```bash
T=$(sbatch --parsable /jobs/train_ckpt.sbatch)     # partición train: 2 nodos × 4 GPUs (todo el clúster)
sleep 40; tail -n 3 /shared/out/train-ckpt-"$T".out
I=$(sbatch --parsable /jobs/inference_burst.sbatch) # partición inference (PriorityTier 10)
watch -n 2 "squeue -o '%.8i %.16j %.9P %.10T %R'"
scontrol show job "$T" | grep -E 'JobState|Restarts|Reason'
```
**Qué observar:** con `PreemptType=preempt/partition_prio` y `PreemptMode=REQUEUE`, el job de training se **expulsa y se
reencola**; la inferencia arranca; al terminar ésta, el training vuelve a correr y su salida muestra `reanudo desde el paso N`.
**Éxito:** calculas cuánto trabajo se perdió (pasos desde el último checkpoint) y explicas el *trade-off* del intervalo de checkpoint.

## 4. Drenar un nodo con avería de GPU (15 min)

```bash
T=$(sbatch --parsable /jobs/train_ckpt.sbatch)
scontrol update NodeName=node2 State=DRAIN Reason="XID 79 en GPU 3"
sinfo -R; squeue
sbatch /jobs/hello_gpu.sbatch; squeue                 # ¿dónde cae el nuevo job?
scontrol update NodeName=node2 State=RESUME
```
**Qué observar:** un nodo `DRAIN` **no corta** los jobs que ya están corriendo (pasa a `DRAINING` y luego `DRAINED`), pero no recibe
nuevos. **Éxito:** explicas la equivalencia con Kubernetes (`kubectl cordon` ≈ DRAIN sin expulsar; `kubectl drain` además desaloja)
y cuándo conviene esperar a que acabe el job o reencolarlo ya (`scontrol requeue`).

## 5. Fallo de un nodo en mitad de un job multinodo y recuperación desde checkpoint (30 min)

```bash
T=$(sbatch --parsable /jobs/train_ckpt.sbatch)
sleep 45; tail -n 2 /shared/out/train-ckpt-"$T".out
# DESDE EL HOST (otra terminal): simula que el nodo 2 se cae
docker stop slurm-node2
# de vuelta en slurm-ctld:
watch -n 5 "sinfo -N; squeue -o '%.8i %.16j %.10T %R'"      # tras SlurmdTimeout=30 s el nodo pasa a DOWN
# DESDE EL HOST: el nodo vuelve
docker start slurm-node2
tail -f /shared/out/train-ckpt-"$T".out
```
**Qué observar:** tras ~30 s (`SlurmdTimeout`) `node2` pasa a `DOWN`; el job termina con `NODE_FAIL` y, por `--requeue` y
`JobRequeue=1`, se reencola y espera (`Resources`). Al volver el nodo (`ReturnToService=2`), el job arranca otra vez y reanuda desde el
último checkpoint. **Éxito:** mides el tiempo hasta detectar el fallo y el trabajo perdido, y propones cómo reducir ambos
(health checks activos, `HealthCheckProgram`, checkpoints asíncronos, *hot spares*).

## Post-mortem (plantilla)

1. Línea de tiempo (detección → mitigación → recuperación) con horas reales.
2. Impacto: GPU-horas perdidas = nº GPUs × (tiempo caído + trabajo rehecho).
3. Causa raíz y por qué el sistema la toleró (o no).
4. Acciones: detección (métricas/alertas), mitigación automática, intervalo de checkpoint óptimo (fórmula de Young:
   $T \approx \sqrt{2 \cdot C \cdot \text{MTBF}}$, con $C$ el coste de escribir un checkpoint; ver la
   [guía 04](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai/)).
