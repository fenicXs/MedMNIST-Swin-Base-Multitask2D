from __future__ import annotations
from typing import Any, Dict, Tuple

import timm
import torch
import torch.nn as nn


def create_backbone(name: str, pretrained: bool, drop_rate: float = 0.0, drop_path_rate: float = 0.0) -> nn.Module:
    """Create a timm backbone that outputs features (no classifier head)."""
    # num_classes=0 => timm returns features for many models
    backbone = timm.create_model(
        name,
        pretrained=pretrained,
        num_classes=0,
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate,
    )
    return backbone


def get_backbone_feat_dim(backbone: nn.Module) -> int:
    if hasattr(backbone, "num_features"):
        return int(backbone.num_features)
    # fallback: try a dummy forward
    x = torch.zeros(1, 3, 224, 224)
    with torch.no_grad():
        y = backbone(x)
    if y.ndim == 2:
        return int(y.shape[1])
    raise RuntimeError(f"Cannot infer backbone feature dim, output shape={tuple(y.shape)}")
