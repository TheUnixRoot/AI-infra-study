#!/bin/bash
#SBATCH --job-name=hello-gpu
#SBATCH --partition=train
#SBATCH --nodes=1
#SBATCH --gres=gpu:fake:2
#SBATCH --output=/shared/out/%x-%j.out
# Ejercicio 1: ¿qué GPUs te asigna Slurm y cómo te las comunica?
srun bash -c 'echo "host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-}"'
sleep 30
