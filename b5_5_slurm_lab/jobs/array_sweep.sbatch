#!/bin/bash
#SBATCH --job-name=hp-sweep
#SBATCH --partition=train
#SBATCH --array=0-7%3
#SBATCH --gres=gpu:fake:1
#SBATCH --output=/shared/out/%x-%A_%a.out
# Ejercicio 2: barrido de hiperparámetros como job array (máximo 3 tareas a la vez: %3).
LRS=(1e-4 2e-4 3e-4 5e-4 1e-3 2e-3 3e-3 5e-3)
echo "tarea ${SLURM_ARRAY_TASK_ID} de ${SLURM_ARRAY_JOB_ID}: lr=${LRS[$SLURM_ARRAY_TASK_ID]} en $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-}"
sleep 20
