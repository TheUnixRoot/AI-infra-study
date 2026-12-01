# Lab local de Slurm con GPUs simuladas

Clúster Slurm de laboratorio en Docker (1 `slurmctld` + 2 nodos `slurmd`, 4 "GPUs" por nodo vía GRES) para practicar lo que
pregunta una entrevista de AI Infra / HPC: `sinfo`, `sbatch`, `squeue`, `scontrol`, arrays, dependencias, particiones con prioridad,
preemption, drenado de nodos y recuperación desde checkpoint. Asignatura **A5 · Operación y fiabilidad de clústeres GPU** del
[Plan de Estudios](https://theunixroot.github.io/AI-infra-study/docs/temario/04-plan-de-estudios-master/); teoría en la
[ficha 04 · K8s y Slurm para IA](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/04_k8s_and_slurm_for_ai/) y su gemelo Kubernetes en
[`b5_4_k8s_gpu_lab/`](../b5_4_k8s_gpu_lab/README.md).

| Pieza | Detalle |
| :--- | :--- |
| Imagen | `debian:trixie-slim` + paquetes `slurm-wlm` (Slurm 24.11 en Debian 13) y `munge`; una sola imagen para todos los roles |
| GPUs | `gres.conf`: `Name=gpu Type=fake File=/dev/fakegpu[0-3]`; los dispositivos los crea `entrypoint.sh` con `mknod c 1 3` (como `/dev/null`), así Slurm asigna GPUs y exporta `CUDA_VISIBLE_DEVICES` igual que con hardware real |
| Particiones | `train` (por defecto, `PriorityTier=1`, `PreemptMode=REQUEUE`) e `inference` (`PriorityTier=10`) con `preempt/partition_prio` |
| Fallos | `SlurmdTimeout=30`, `ReturnToService=2`, `JobRequeue=1`; volumen `/shared` común para checkpoints y salidas |
| Jobs | `jobs/hello_gpu.sbatch`, `array_sweep.sbatch`, `train_ckpt.sbatch` (+ `train_ckpt.py`, checkpoint atómico y reanudación), `inference_burst.sbatch` |

## Uso

```bash
./run.sh --smoke-test      # estático y sin construir nada (< 5 s): bash -n, py_compile, compose config, coherencia slurm.conf/gres.conf, tests
./run.sh                   # construye (~300 MB), levanta el clúster y lanza un job de prueba
docker exec -it slurm-ctld bash
# ejercicios: LAB_SLURM.md
docker compose -f docker-compose.yml down -v   # al terminar (borra también los volúmenes)
```

Para simplificar en contenedores: sin cgroups (`ProctrackType=proctrack/linuxproc`, `TaskPlugin=task/none`), sin contabilidad
(`sacct` no disponible: usa `scontrol show job`) y `SlurmdParameters=config_overrides` (los nodos usan la CPU declarada aunque el
contenedor vea otra). En un clúster real usarías `proctrack/cgroup` + `task/cgroup` y `slurmdbd`.

## Estado de verificación

🟡 **Verificado solo de forma estática** (`./run.sh --smoke-test` en verde: sintaxis, `docker compose config`, coherencia de
`slurm.conf` con `gres.conf` y tests del checkpoint/restart). La imagen **no se ha podido construir ni ejecutar** en el PC de
referencia por falta de espacio en el disco de Docker; la primera ejecución real puede requerir ajustes. No hay resultados simulados.
