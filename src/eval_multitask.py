from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import torch
from rich.console import Console

from src.data.medmnist2d import MEDMNIST2D_FLAGS, make_all_tasks
from src.models.multitask_swin import MultiTaskSwin
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.dist import init_distributed, is_main_process
from src.utils.eval_helpers import average_metrics, evaluate_one
from src.utils.seed import seed_everything

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--split", type=str, choices=["val", "test"], default="test")
    p.add_argument("--ddp", action="store_true", help="Enable Distributed (torchrun)")
    p.add_argument("--use_ema", action="store_true", help="If set, prefer EMA weights if present")
    p.add_argument("--data_root", type=str, default=None, help="Override data.root in config")
    p.add_argument("--tasks", type=str, default=None, help="Comma-separated dataset flags (default: config tasks.include)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.data_root is not None:
        cfg["data"]["root"] = args.data_root
    if args.tasks is not None:
        override = [t.strip() for t in args.tasks.split(",") if t.strip()]
        cfg["tasks"]["include"] = override

    dist_info = init_distributed()
    distributed = bool(args.ddp and dist_info.is_distributed)
    seed_everything(int(cfg["run"]["seed"]) + dist_info.rank)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if distributed:
        device = torch.device("cuda", dist_info.local_rank)

    dcfg = cfg["data"]
    data_flags = list(cfg["tasks"]["include"])
    if not data_flags:
        data_flags = MEDMNIST2D_FLAGS

    tasks = make_all_tasks(
        data_flags=data_flags,
        root=str(dcfg["root"]),
        image_size=int(dcfg["image_size"]),
        batch_size=int(dcfg["batch_size"]),
        num_workers=int(dcfg["num_workers"]),
        pin_memory=bool(dcfg["pin_memory"]),
        distributed=distributed,
    )
    task_specs = {name: td.spec for name, td in tasks.items()}

    mcfg = cfg["model"]
    model = MultiTaskSwin(
        backbone_name=str(mcfg["backbone_name"]),
        pretrained=False,  # evaluating from checkpoint
        task_specs=task_specs,
        drop_rate=float(mcfg.get("drop_rate", 0.0)),
        drop_path_rate=float(mcfg.get("drop_path_rate", 0.0)),
    ).to(device)

    ckpt = load_checkpoint(args.ckpt, map_location="cpu")
    use_ema = bool(args.use_ema) or bool(cfg.get("eval", {}).get("use_ema", False))
    state = ckpt.get("ema") if (use_ema and "ema" in ckpt) else ckpt["model"]
    model.load_state_dict(state, strict=True)

    threshold = float(cfg["eval"]["threshold"])
    split = args.split

    per_task = {}
    for name, td in tasks.items():
        loader = td.val_loader if split == "val" else td.test_loader
        m = evaluate_one(model, loader, device=device, spec=td.spec, threshold=threshold, distributed=distributed)
        per_task[name] = m

    avg = average_metrics(per_task)

    if is_main_process():
        console.print(f"{split.upper()} | avg_auc={avg.auc:.4f} | avg_acc={avg.acc:.4f}")
        for name, m in per_task.items():
            console.print(f"  {name:12s} | auc={m.auc:.4f} | acc={m.acc:.4f}")


if __name__ == "__main__":
    main()
