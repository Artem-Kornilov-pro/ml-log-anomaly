"""TreeSHAP explanations, oriented so that a positive contribution pushes towards *anomaly*.

- RandomForest: SHAP values of the anomaly-class probability.
- IsolationForest: TreeSHAP explains the expected path length, where *longer* means *more
  normal*, so the sign is flipped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

from loganomaly.models import IsolationForestDetector, RandomForestDetector, TreeDetector


@dataclass
class Driver:
    """One feature's contribution to a single session's decision."""

    feature: str
    label: str
    value: float
    typical: float
    contribution: float

    @property
    def is_template(self) -> bool:
        return self.feature.startswith("T") and self.feature[1:].isdigit()

    def describe(self) -> str:
        if self.is_template:
            return f"'{self.label}' occurred {self.value:g}x (typical {self.typical:g}x)"
        return f"{self.label} = {self.value:g} (typical {self.typical:g})"

    @property
    def direction(self) -> str:
        if self.value > self.typical:
            return "more than usual"
        if self.value < self.typical:
            return "less than usual"
        return "as usual"

    def to_dict(self) -> dict:
        return {
            "feature": self.feature,
            "label": self.label,
            "value": float(self.value),
            "typical": float(self.typical),
            "direction": self.direction,
            "text": self.describe(),
            "contribution": float(self.contribution),
        }


class SessionExplainer:
    def __init__(self, detector: TreeDetector, typical: pd.Series, labels: dict[str, str]):
        if not isinstance(detector, IsolationForestDetector | RandomForestDetector):
            raise TypeError(f"{type(detector).__name__} is not explainable with TreeSHAP")
        self.detector = detector
        self.typical = typical.reindex(detector.feature_names).fillna(0.0)
        self.labels = labels
        self._explainer = shap.TreeExplainer(detector.model)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP matrix (sessions x features), positive = towards anomaly."""
        values = self._explainer.shap_values(X[self.detector.feature_names].to_numpy())
        values = np.asarray(values)
        if isinstance(self.detector, RandomForestDetector):
            values = values[..., 1] if values.ndim == 3 else values
        else:
            values = -values
        return pd.DataFrame(values, index=X.index, columns=self.detector.feature_names)

    def drivers(self, x: pd.Series, contribution: pd.Series, k: int = 5) -> list[Driver]:
        """Top-``k`` features that pushed this session towards anomaly."""
        top = contribution[contribution > 0].sort_values(ascending=False).head(k)
        return [
            Driver(
                feature=f,
                label=self.labels.get(f, f),
                value=float(x[f]),
                typical=float(self.typical[f]),
                contribution=float(c),
            )
            for f, c in top.items()
        ]

    def explain(self, X: pd.DataFrame, k: int = 5) -> dict[str, list[Driver]]:
        contrib = self.contributions(X)
        return {idx: self.drivers(X.loc[idx], contrib.loc[idx], k) for idx in X.index}


def typical_values(X_train: pd.DataFrame, y_train: np.ndarray | None = None) -> pd.Series:
    """Median feature values of training sessions (normal ones only, when labels exist)."""
    if y_train is not None and (np.asarray(y_train) == 0).any():
        X_train = X_train[np.asarray(y_train) == 0]
    return X_train.median()
