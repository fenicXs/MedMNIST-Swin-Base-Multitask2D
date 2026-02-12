from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

from timm.utils import ModelEmaV2

from src.data.medmnist2d import MEDMNIST2D_FLAGS, build_task_specs, make_all_tasks
from src.models.multitask_swin import MultiTaskSwin
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import load_config
from src.utils.dist import DistInfo, barrier, init_distributed, is_main_process
from src.utils.eval_helpers import average_metrics, evaluate_one
from src.utils.seed import seed_everything

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Path to yaml config.")
    p.add_argument("--ddp", action="store_true", help="Enable DistributedDataParallel (torchrun).")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume.")
    p.add_argument("--data_root", type=str, default=None, help="Override data.root in config")
    p.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Comma-separated dataset flags to train (default: config tasks.include)",
    )
    return p.parse_args()


def cosine_warmup_lr(
    epoch: int,
    step_in_epoch: int,
    steps_per_epoch: int,
    *,
    base_lr: float,
    min_lr: float,
    warmup_epochs: int,
    total_epochs: int,
) -> float:
    cur_step = epoch * steps_per_epoch + step_in_epoch
    total_steps = total_epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    if warmup_steps > 0 and cur_step < warmup_steps:
        return base_lr * float(cur_step) / float(max(1, warmup_steps))

    progress = float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def compute_task_loss(spec, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if spec.task == "multi-label":
        # y: (B, L)
        y = y.to(dtype=torch.float32)
        if y.ndim == 1:
            y = y.unsqueeze(1)
        return nn.functional.binary_cross_entropy_with_logits(logits, y)
    else:
        # y: (B, 1) or scalar-like => (B,)
        y = y.reshape(-1).to(dtype=torch.long)
        return nn.functional.cross_entropy(logits, y)


def _set_all_train_samplers_epoch(tasks, epoch: int) -> None:
    for td in tasks.values():
        s = getattr(td.train_loader, "sampler", None)
        if s is not None and hasattr(s, "set_epoch"):
            s.set_epoch(epoch)


def _make_task_probabilities(tasks, alpha: float) -> tuple[list[str], np.ndarray]:
    names = list(tasks.keys())
    sizes = np.asarray([tasks[n].train_size for n in names], dtype=np.float64)
    w = np.power(sizes, float(alpha))
    w = w / w.sum()
    return names, w


def _make_schedule(names: list[str], probs: np.ndarray, steps: int, seed: int, epoch: int) -> list[str]:
    rng = np.random.RandomState(seed + epoch)
    idx = rng.choice(len(names), size=int(steps), replace=True, p=probs)
    return [names[i] for i in idx]


@torch.no_grad()
def evaluate_all(
    model,
    tasks,
    *,
    device: torch.device,
    split: str,
    threshold: float,
    distributed: bool,
) -> Dict[str, Any]:
    per_task = {}
    for name, td in tasks.items():
        loader = td.val_loader if split == "val" else td.test_loader
        m = evaluate_one(model, loader, device=device, spec=td.spec, threshold=threshold, distributed=distributed)
        per_task[name] = m
    avg = average_metrics(per_task)
    return {"per_task": per_task, "avg": avg}


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.data_root is not None:
        cfg["data"]["root"] = args.data_root

    # tasks override
    if args.tasks is not None:
        override = [t.strip() for t in args.tasks.split(",") if t.strip()]
        cfg["tasks"]["include"] = override

    dist_info = init_distributed()
    distributed = bool(args.ddp and dist_info.is_distributed)

    # Global randomness: seed + rank (good for aug); BUT schedule uses base seed only.
    seed_everything(int(cfg["run"]["seed"]) + dist_info.rank)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if distributed:
        device = torch.device("cuda", dist_info.local_rank)

    # Outputs
    run_name = str(cfg["run"]["name"])
    out_root = Path(cfg["run"]["output_dir"]) / run_name
    ckpt_dir = out_root / "checkpoints"
    if is_main_process():
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(str(out_root)) if is_main_process() else None

    # Data
    dcfg = cfg["data"]
    data_flags = list(cfg["tasks"]["include"])
    # Safety: if user passes empty, use all 12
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

    if is_main_process():
        console.print(f"Tasks ({len(tasks)}): {list(tasks.keys())}")
        for n, td in tasks.items():
            console.print(f"  - {n}: task={td.spec.task}, n_classes={td.spec.num_classes}, train_size={td.train_size}")

    # Model
    mcfg = cfg["model"]
    model = MultiTaskSwin(
        backbone_name=str(mcfg["backbone_name"]),
        pretrained=bool(mcfg["pretrained"]),
        task_specs=task_specs,
        drop_rate=float(mcfg.get("drop_rate", 0.0)),
        drop_path_rate=float(mcfg.get("drop_path_rate", 0.0)),
    ).to(device)

    # DDP: heads are unused depending on sampled dataset -> find_unused_parameters=True is required.
    if distributed:
        model = DDP(
            model,
            device_ids=[dist_info.local_rank],
            output_device=dist_info.local_rank,
            find_unused_parameters=True,
        )

    # Optim
    ocfg = cfg["optim"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(ocfg["lr"]),
        weight_decay=float(ocfg["weight_decay"]),
        betas=tuple(float(b) for b in ocfg.get("betas", [0.9, 0.999])),
    )

    # AMP
    tcfg = cfg["train"]
    amp = bool(tcfg.get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # EMA
    ema = None
    ema_cfg = tcfg.get("ema", {}) or {}
    if bool(ema_cfg.get("enabled", False)):
        raw = model.module if isinstance(model, DDP) else model
        ema = ModelEmaV2(raw, decay=float(ema_cfg.get("decay", 0.999)), device=ema_cfg.get("device", None))

    # Resume
    start_epoch = 0
    best_avg_auc = -1.0
    if args.resume:
        ckpt = load_checkpoint(args.resume, map_location="cpu")
        raw = model.module if isinstance(model, DDP) else model
        raw.load_state_dict(ckpt["model"], strict=True)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "epoch" in ckpt:
            start_epoch = int(ckpt["epoch"]) + 1
        best_avg_auc = float(ckpt.get("best_metric", best_avg_auc))
        if ema is not None and "ema" in ckpt:
            ema.module.load_state_dict(ckpt["ema"], strict=True)

    epochs = int(tcfg["epochs"])
    threshold = float(cfg["eval"]["threshold"])
    steps_per_epoch_cfg = cfg.get("multitask", {}).get("steps_per_epoch", None)
    alpha = float(cfg.get("multitask", {}).get("sampling_alpha", 1.0))
    log_interval = int(tcfg.get("log_interval", 50))
    grad_clip = float(tcfg.get("grad_clip_norm", 0.0))

    # Steps per epoch default: sum of train loader lengths
    if steps_per_epoch_cfg is None:
        steps_per_epoch = int(sum(len(td.train_loader) for td in tasks.values()))
    else:
        steps_per_epoch = int(steps_per_epoch_cfg)

    if is_main_process():
        console.print(f"steps_per_epoch={steps_per_epoch} (alpha={alpha})")

    # Main train loop
    scfg = cfg["sched"]
    base_lr = float(ocfg["lr"])
    min_lr = float(scfg["min_lr"])
    warmup_epochs = int(scfg.get("warmup_epochs", 0))

    for epoch in range(start_epoch, epochs):
        # For samplers
        _set_all_train_samplers_epoch(tasks, epoch)

        names, probs = _make_task_probabilities(tasks, alpha=alpha)
        schedule = _make_schedule(names, probs, steps_per_epoch, seed=int(cfg["run"]["seed"]), epoch=epoch)

        # Iterators per task
        iters = {n: iter(tasks[n].train_loader) for n in names}
        reload_counts = {n: 0 for n in names}

        model.train()
        running_loss = 0.0

        if is_main_process():
            pbar = tqdm(total=steps_per_epoch, desc=f"epoch {epoch}", leave=False)
        else:
            pbar = None

        for step, task_name in enumerate(schedule):
            try:
                x, y = next(iters[task_name])
            except StopIteration:
                # restart iterator (optionally reshuffle)
                reload_counts[task_name] += 1
                s = getattr(tasks[task_name].train_loader, "sampler", None)
                if s is not None and hasattr(s, "set_epoch"):
                    s.set_epoch(epoch * 1000 + reload_counts[task_name])
                iters[task_name] = iter(tasks[task_name].train_loader)
                x, y = next(iters[task_name])

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            lr = cosine_warmup_lr(
                epoch,
                step,
                steps_per_epoch,
                base_lr=base_lr,
                min_lr=min_lr,
                warmup_epochs=warmup_epochs,
                total_epochs=epochs,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)

            device_type = "cuda" if x.is_cuda else "cpu"
            with torch.amp.autocast(device_type=device_type, enabled=amp):
                logits = model(x, task_name)
                loss = compute_task_loss(tasks[task_name].spec, logits, y)

            scaler.scale(loss).backward()

            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optimizer)
            scaler.update()

            # EMA update
            if ema is not None:
                raw = model.module if isinstance(model, DDP) else model
                ema.update(raw)

            running_loss += float(loss.item())

            if pbar is not None:
                pbar.update(1)
                if step % log_interval == 0:
                    pbar.set_postfix({"loss": f"{running_loss / (step + 1):.4f}", "lr": f"{lr:.2e}", "task": task_name})

        if pbar is not None:
            pbar.close()

        train_loss = running_loss / float(steps_per_epoch)

        # Choose eval model (EMA or raw)
        eval_use_ema = bool(cfg.get("eval", {}).get("use_ema", True))
        eval_model = model
        if ema is not None and eval_use_ema:
            eval_model = ema.module
            if distributed:
                # DDP wraps model, EMA is raw module; that's fine for eval (no sync needed).
                pass

        # Validation
        val_out = evaluate_all(eval_model, tasks, device=device, split="val", threshold=threshold, distributed=distributed)
        val_avg = val_out["avg"]
        val_per = val_out["per_task"]

        if is_main_process():
            console.print(f"Epoch {epoch:03d} | loss={train_loss:.4f} | AVG  | auc={val_avg.auc:.4f} | acc={val_avg.acc:.4f}")
            if writer is not None:
                writer.add_scalar("train/loss", train_loss, epoch)
                writer.add_scalar("val/avg_auc", val_avg.auc, epoch)
                writer.add_scalar("val/avg_acc", val_avg.acc, epoch)
                for name, m in val_per.items():
                    writer.add_scalar(f"val/{name}_auc", m.auc, epoch)
                    writer.add_scalar(f"val/{name}_acc", m.acc, epoch)

            # Save last
            extra = {}
            if ema is not None:
                extra["ema"] = ema.module.state_dict()
            save_checkpoint(
                ckpt_dir / "last.pt",
                model.module if isinstance(model, DDP) else model,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=best_avg_auc,
                extra=extra,
            )

            # Save best (by avg AUC)
            if val_avg.auc > best_avg_auc:
                best_avg_auc = float(val_avg.auc)
                save_checkpoint(
                    ckpt_dir / "best.pt",
                    model.module if isinstance(model, DDP) else model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_metric=best_avg_auc,
                    extra=extra,
                )

    # Test on best checkpoint
    barrier()
    best_path = ckpt_dir / "best.pt"
    ckpt = load_checkpoint(str(best_path), map_location="cpu")
    raw = model.module if isinstance(model, DDP) else model

    # Load EMA if requested and present
    use_ema = bool(cfg.get("eval", {}).get("use_ema", True))
    if use_ema and ("ema" in ckpt):
        raw.load_state_dict(ckpt["ema"], strict=True)
    else:
        raw.load_state_dict(ckpt["model"], strict=True)

    test_out = evaluate_all(raw, tasks, device=device, split="test", threshold=threshold, distributed=distributed)
    test_avg = test_out["avg"]
    test_per = test_out["per_task"]

    if is_main_process():
        console.print(f"Training complete. Best val avg_auc={best_avg_auc:.4f}")
        console.print(f"TEST | avg_auc={test_avg.auc:.4f} | avg_acc={test_avg.acc:.4f}")
        # Print per-dataset
        for name, m in test_per.items():
            console.print(f"  {name:12s} | auc={m.auc:.4f} | acc={m.acc:.4f}")

        if writer is not None:
            writer.add_scalar("test/avg_auc", test_avg.auc, epochs)
            writer.add_scalar("test/avg_acc", test_avg.acc, epochs)
            for name, m in test_per.items():
                writer.add_scalar(f"test/{name}_auc", m.auc, epochs)
                writer.add_scalar(f"test/{name}_acc", m.acc, epochs)
            writer.close()


if __name__ == "__main__":
    main()
