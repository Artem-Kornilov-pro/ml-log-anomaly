"""Detection metrics on the held-out split."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def detection_metrics(y_true: np.ndarray, scores: np.ndarray, alerts: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(int)
    alerts = np.asarray(alerts).astype(int)
    tp = int(((alerts == 1) & (y_true == 1)).sum())
    fp = int(((alerts == 1) & (y_true == 0)).sum())
    fn = int(((alerts == 0) & (y_true == 1)).sum())
    both_classes = 0 < y_true.sum() < len(y_true)
    continuous = len(np.unique(scores)) > 2
    return {
        "precision": float(precision_score(y_true, alerts, zero_division=0)),
        "recall": float(recall_score(y_true, alerts, zero_division=0)),
        "f1": float(f1_score(y_true, alerts, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if both_classes and continuous else None,
        "pr_auc": (
            float(average_precision_score(y_true, scores)) if both_classes and continuous else None
        ),
        "alerts": int(alerts.sum()),
        "alert_rate": float(alerts.mean()) if len(alerts) else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }
