"""Metrics phân loại tính trên toàn epoch, không trung bình theo batch."""

from __future__ import annotations

import math
from collections.abc import Sequence

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def compute_classification_metrics(targets: Sequence[int], predictions: Sequence[int]) -> dict[str, float]:
    if len(targets) == 0:
        raise ValueError("Không thể tính metrics trên tập rỗng.")
    if len(targets) != len(predictions):
        raise ValueError("Số targets và predictions không bằng nhau.")
    metrics = {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_precision": float(precision_score(targets, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(targets, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(targets, predictions, average="weighted", zero_division=0)),
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise RuntimeError(f"Metric chứa NaN/Inf: {metrics}")
    return metrics
