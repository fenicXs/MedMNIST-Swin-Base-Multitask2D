from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


def save_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    best_metric: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt: Dict[str, Any] = {
        "model": model.state_dict(),
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    if epoch is not None:
        ckpt["epoch"] = int(epoch)
    if best_metric is not None:
        ckpt["best_metric"] = float(best_metric)
    if extra:
        ckpt.update(extra)

    torch.save(ckpt, str(path))


def load_checkpoint(path: str, map_location: str = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location)
