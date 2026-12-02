"""Metrics for multilabel ECG classification."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from dataloader import DEFAULT_LABELS


def compute_multilabel_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels=DEFAULT_LABELS,
    threshold: float = 0.5,
) -> dict:
    targets = np.asarray(targets, dtype=np.int32)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 2 or probabilities.shape != targets.shape:
        raise ValueError("targets and probabilities must have the same [records, classes] shape")
    if targets.shape[1] != len(labels):
        raise ValueError(f"expected {len(labels)} classes, got {targets.shape[1]}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be within [0, 1]")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities contain non-finite values")

    predicted = (probabilities >= threshold).astype(np.int32)
    per_class = {}
    aps, f1s, aucs = [], [], []
    for index, label in enumerate(labels):
        truth = targets[:, index]
        score = probabilities[:, index]
        ap = None
        f1 = None
        auc = None
        if truth.size and np.unique(truth).size == 2:
            ap = float(average_precision_score(truth, score))
            auc = float(roc_auc_score(truth, score))
            aps.append(ap)
            aucs.append(auc)
        if truth.size:
            f1 = float(f1_score(truth, predicted[:, index], zero_division=0))
            f1s.append(f1)
        per_class[label] = {"average_precision": ap, "f1_at_threshold": f1, "roc_auc": auc}

    mean = lambda values: float(np.mean(values)) if values else None
    return {
        "threshold": float(threshold),
        "macro_average_precision": mean(aps),
        "macro_f1": mean(f1s),
        "macro_roc_auc": mean(aucs),
        "per_class": per_class,
    }
