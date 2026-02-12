from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass
class Metrics:
    auc: float
    acc: float


def _safe_binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return float("nan")


def multilabel_auc_and_acc(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Metrics:
    """Multi-label: macro AUC over labels + micro accuracy over all label entries."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    assert y_true.shape == y_score.shape, (y_true.shape, y_score.shape)

    aucs = []
    for j in range(y_true.shape[1]):
        auc = _safe_binary_auc(y_true[:, j], y_score[:, j])
        if not np.isnan(auc):
            aucs.append(auc)
    auc = float(np.mean(aucs)) if aucs else float("nan")

    y_pred = (y_score >= threshold).astype(np.int64)
    acc = float((y_pred == y_true.astype(np.int64)).mean())
    return Metrics(auc=auc, acc=acc)


def multiclass_auc_and_acc(y_true: np.ndarray, y_proba: np.ndarray) -> Metrics:
    """Multi-class: macro one-vs-rest AUC + accuracy."""
    y_true = np.asarray(y_true).astype(np.int64).reshape(-1)
    y_proba = np.asarray(y_proba).astype(np.float64)
    n_classes = y_proba.shape[1]

    # Accuracy
    y_pred = y_proba.argmax(axis=1)
    acc = float((y_pred == y_true).mean())

    # AUC: try sklearn multi_class first; fallback to per-class OVR if missing classes
    auc = float("nan")
    try:
        if n_classes == 2:
            auc = float(roc_auc_score(y_true, y_proba[:, 1]))
        else:
            auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
    except ValueError:
        # per-class OVR macro over valid classes
        aucs = []
        for k in range(n_classes):
            yk = (y_true == k).astype(np.int64)
            if yk.sum() == 0 or yk.sum() == yk.shape[0]:
                continue
            try:
                aucs.append(float(roc_auc_score(yk, y_proba[:, k])))
            except ValueError:
                pass
        auc = float(np.mean(aucs)) if aucs else float("nan")

    return Metrics(auc=auc, acc=acc)
