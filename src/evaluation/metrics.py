# src/evaluation/metrics.py
from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> Dict[str, float]:
    """
    Compute classification metrics for a binary classification task.

    Parameters
    ----------
    y_true:
        Ground-truth labels.
    y_pred:
        Predicted class labels.
    y_score:
        Positive-class scores or probabilities. Used for ROC-AUC.

    Returns
    -------
    dict
        Accuracy, precision, recall, F1, ROC-AUC.
    """
    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float("nan"),
    }

    if y_score is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            metrics["roc_auc"] = float("nan")

    return metrics


def mean_and_std(values: list[float]) -> tuple[float, float]:
    """Return mean and standard deviation for a list of numeric values."""
    arr = np.asarray(values, dtype=float)
    return float(np.nanmean(arr)), float(np.nanstd(arr))
