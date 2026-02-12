from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from src.models.multitask_swin import TaskSpec
from src.utils.metrics import Metrics, multiclass_auc_and_acc, multilabel_auc_and_acc


@torch.no_grad()
def _gather_arrays_distributed(y_score: np.ndarray, y_true: np.ndarray, idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All-gather numpy arrays via all_gather_object."""
    import torch.distributed as dist

    world = dist.get_world_size()
    gathered_scores = [None for _ in range(world)]
    gathered_true = [None for _ in range(world)]
    gathered_idxs = [None for _ in range(world)]
    dist.all_gather_object(gathered_scores, y_score)
    dist.all_gather_object(gathered_true, y_true)
    dist.all_gather_object(gathered_idxs, idxs)

    y_score = np.concatenate(gathered_scores, axis=0)
    y_true = np.concatenate(gathered_true, axis=0)
    idxs = np.concatenate(gathered_idxs, axis=0)
    return y_score, y_true, idxs


def _dedup_by_idx(y_score: np.ndarray, y_true: np.ndarray, idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(idxs)
    idxs = idxs[order]
    y_score = y_score[order]
    y_true = y_true[order]
    _, uniq_pos = np.unique(idxs, return_index=True)
    return y_score[uniq_pos], y_true[uniq_pos]


@torch.no_grad()
def evaluate_one(
    model,
    loader,
    *,
    device: torch.device,
    spec: TaskSpec,
    threshold: float,
    distributed: bool,
) -> Metrics:
    model.eval()

    scores_list = []
    targets_list = []
    idxs_list = []

    for x, y, idx in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x, spec.name)

        if spec.task == "multi-label":
            scores = torch.sigmoid(logits).detach().cpu().numpy()
            y_true = y.numpy().astype(np.int64)
        else:
            proba = torch.softmax(logits, dim=1).detach().cpu().numpy()
            scores = proba
            # y is shape (B, 1) typically
            y_true = y.numpy().astype(np.int64).reshape(-1)

        scores_list.append(scores)
        targets_list.append(y_true)
        idxs_list.append(idx.numpy())

    y_score = np.concatenate(scores_list, axis=0)
    y_true = np.concatenate(targets_list, axis=0)
    idxs = np.concatenate(idxs_list, axis=0)

    if distributed:
        y_score, y_true, idxs = _gather_arrays_distributed(y_score, y_true, idxs)

    y_score, y_true = _dedup_by_idx(y_score, y_true, idxs)

    if spec.task == "multi-label":
        return multilabel_auc_and_acc(y_true=y_true, y_score=y_score, threshold=threshold)
    else:
        return multiclass_auc_and_acc(y_true=y_true, y_proba=y_score)


def average_metrics(metrics: Dict[str, Metrics]) -> Metrics:
    aucs = [m.auc for m in metrics.values() if not np.isnan(m.auc)]
    accs = [m.acc for m in metrics.values() if not np.isnan(m.acc)]
    return Metrics(
        auc=float(np.mean(aucs)) if aucs else float("nan"),
        acc=float(np.mean(accs)) if accs else float("nan"),
    )
