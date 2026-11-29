#!/bin/bash
#SBATCH --job-name=inference-burst
#SBATCH --partition=inference
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:fake:4
#SBATCH --time=5
#SBATCH --output=/shared/out/%x-%j.out
# Ejercicio 3: un pico de inferencia necesita todas las GPUs; la partición inference (PriorityTier 10) expulsa a training.
srun bash -c 'echo "inferencia en $(hostname) con GPUs ${CUDA_VISIBLE_DEVICES:-}"; sleep 45'
