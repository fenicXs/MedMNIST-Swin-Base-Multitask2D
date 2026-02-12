#!/bin/bash
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH --array=0-2
#SBATCH -J medmnist2d_mt_seed

seeds=(42 43 44)
SEED=${seeds[$SLURM_ARRAY_TASK_ID]}
BASE=configs/medmnist2d_swinb_224_multitask.yaml

mkdir -p configs/generated
python scripts/make_seed_configs.py --base ${BASE} --seeds ${SEED}

CFG=configs/generated/medmnist2d_swinb_224_multitask_seed${SEED}.yaml
mkdir -p runs/medmnist2d_swinb_224_multitask_seed${SEED}
python -m src.train_multitask --config ${CFG} |& tee runs/medmnist2d_swinb_224_multitask_seed${SEED}/train.log
