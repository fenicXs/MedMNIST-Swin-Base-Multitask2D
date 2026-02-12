#!/bin/bash
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -J medmnist2d_mt

CONFIG=${1:-configs/medmnist2d_swinb_224_multitask.yaml}

mkdir -p runs

python -m src.train_multitask --config ${CONFIG} |& tee runs/slurm_train.log
