# MedMNIST2D Multi-Task Swin (12 datasets, 1 backbone)

This repo trains **one shared Swin Transformer backbone** with **dataset-specific heads** over all **12 MedMNIST v2 2D datasets**.

Why heads? Because the 12 tasks include **multi-class**, **binary**, **multi-label (ChestMNIST, 14 labels)**, and **ordinal (RetinaMNIST)**. A single shared head is nonsense.

## What matches the MedMNIST v2 benchmark
- Uses the official MedMNIST dataset splits (train/val/test) via the `medmnist` package.
- Evaluates **AUC + ACC** per dataset and reports unweighted averages across datasets.
- Uses **224×224** resized inputs (MedMNIST benchmark reports 224-input baselines).

## Repo layout
```text
medmnist-swin-multitask2d/
├── configs/
│   └── medmnist2d_swinb_224_multitask.yaml
├── scripts/
│   ├── slurm_train_multitask.sh
│   └── slurm_sweep_seeds.sh
└── src/
    ├── train_multitask.py
    ├── eval_multitask.py
    ├── data/medmnist2d.py
    ├── models/multitask_swin.py
    └── utils/
```

## Install
```bash
pip install -r requirements.txt
```

## Configure data root
Edit the config:
- `data.root: /scratch/<you>/medmnist_data` (must exist and be writable)

## Train (single GPU)
```bash
python -m src.train_multitask --config configs/medmnist2d_swinb_224_multitask.yaml
```

## Train (DDP, e.g. 4 GPUs)
```bash
torchrun --nproc_per_node=4 -m src.train_multitask --config configs/medmnist2d_swinb_224_multitask.yaml --ddp
```

## Evaluate a checkpoint (per-dataset + averages)
```bash
python -m src.eval_multitask \
  --config configs/medmnist2d_swinb_224_multitask.yaml \
  --ckpt runs/medmnist2d_swinb_224_multitask/checkpoints/best.pt \
  --split test
```

## 3+ seeds (recommended)
Generate seed-specific configs and run:

```bash
mkdir -p configs/generated

python scripts/make_seed_configs.py \
  --base configs/medmnist2d_swinb_224_multitask.yaml \
  --seeds 42 43 44

for s in 42 43 44; do
  mkdir -p runs/medmnist2d_swinb_224_multitask_seed${s}
  python -m src.train_multitask --config configs/generated/medmnist2d_swinb_224_multitask_seed${s}.yaml |& \
    tee runs/medmnist2d_swinb_224_multitask_seed${s}/train.log
done
```

Then compute mean±std from the logs:
```bash
python scripts/parse_multitask_logs.py --glob 'runs/medmnist2d_swinb_224_multitask_seed*/train.log'
```

## Notes
- DDP uses `find_unused_parameters=True` because each step trains **one dataset head** and the other heads are unused in that step.
- EMA is supported (optional) via `timm.utils.ModelEmaV2`.

