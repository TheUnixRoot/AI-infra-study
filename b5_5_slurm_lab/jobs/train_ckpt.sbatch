#!/bin/bash
#SBATCH --job-name=train-ckpt
#SBATCH --partition=train
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:fake:4
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/shared/out/%x-%j.out
# Ejercicios 3 y 5: entrenamiento multinodo que sobrevive a preemption y a la caída de un nodo gracias al checkpoint.
srun python3 /jobs/train_ckpt.py --steps "${STEPS:-180}" --ckpt-every 10 --ckpt "/shared/ckpt/${SLURM_JOB_NAME}.json"
