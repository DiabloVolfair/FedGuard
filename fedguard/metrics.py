"""Evaluation metrics for imbalanced fraud detection.

Accuracy is misleading here (predicting "never fraud" scores 99.9%), so the
main metrics are precision, recall, F1, ROC-AUC and PR-AUC (average precision).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    has_both = len(np.unique(y_true)) == 2
    out = {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, prob) if has_both else float("nan"),
        "pr_auc": average_precision_score(y_true, prob) if has_both else float("nan"),
        "threshold": threshold,
    }
    out.update(best_f1(y_true, prob))
    return {k: float(v) for k, v in out.items()}


def best_f1(y_true: np.ndarray, prob: np.ndarray) -> dict:
    """Best achievable F1 over all thresholds (how good the ranking is)."""
    if len(np.unique(y_true)) < 2:
        return {"best_f1": float("nan"), "best_threshold": float("nan")}
    p, r, t = precision_recall_curve(y_true, prob)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.nanargmax(f1[:-1])) if len(t) else 0
    return {"best_f1": float(f1[i]), "best_threshold": float(t[i]) if len(t) else 0.5}
