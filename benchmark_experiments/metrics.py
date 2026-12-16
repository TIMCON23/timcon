from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def ranking_and_threshold_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predictions = np.asarray(predictions, dtype=int)
    metrics: dict[str, float] = {}

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
        metrics["pr_auc"] = float(average_precision_score(y_true, scores))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")

    metrics["precision"] = float(precision_score(y_true, predictions, zero_division=0))
    metrics["recall"] = float(recall_score(y_true, predictions, zero_division=0))
    metrics["f1"] = float(f1_score(y_true, predictions, zero_division=0))
    return metrics
