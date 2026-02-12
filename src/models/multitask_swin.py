from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from .timm_factory import create_backbone, get_backbone_feat_dim


@dataclass(frozen=True)
class TaskSpec:
    name: str
    task: str  # 'multi-class' | 'binary-class' | 'multi-label' | 'ordinal-regression'
    num_classes: int  # for multi-label, this is number of labels (e.g., 14)


class MultiTaskSwin(nn.Module):
    """Shared Swin backbone + dataset-specific linear heads."""

    def __init__(
        self,
        *,
        backbone_name: str,
        pretrained: bool,
        task_specs: Dict[str, TaskSpec],
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone = create_backbone(backbone_name, pretrained, drop_rate=drop_rate, drop_path_rate=drop_path_rate)
        feat_dim = get_backbone_feat_dim(self.backbone)

        heads = {}
        for tname, spec in task_specs.items():
            heads[tname] = nn.Linear(feat_dim, int(spec.num_classes))
        self.heads = nn.ModuleDict(heads)
        self.task_specs = task_specs

    def forward(self, x: torch.Tensor, task_name: str) -> torch.Tensor:
        if task_name not in self.heads:
            raise KeyError(f"Unknown task_name={task_name}. Available: {list(self.heads.keys())}")
        feat = self.backbone(x)
        return self.heads[task_name](feat)
