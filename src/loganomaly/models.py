"""Detectors with a common interface: higher score = more anomalous."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import precision_recall_curve

DEFAULT_RULE = r"exception|error|fail|interrupt|not found|not belong"


@dataclass
class Detector(ABC):
    """A fitted scorer plus the threshold that turns scores into alerts."""

    name: str
    feature_names: list[str]
    threshold: float
    params: dict = field(default_factory=dict)

    @abstractmethod
    def _score(self, X: np.ndarray) -> np.ndarray: ...

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self._score(X[self.feature_names].to_numpy())

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.score(X) >= self.threshold).astype(int)

    def save(self, directory: Path) -> Path:
        path = directory / f"{self.name}.joblib"
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path) -> Detector:
        return joblib.load(path)


@dataclass
class TreeDetector(Detector):
    """Detector backed by a tree ensemble, so TreeSHAP can explain it."""

    model: IsolationForest | RandomForestClassifier | None = None


@dataclass
class IsolationForestDetector(TreeDetector):
    def _score(self, X: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(X)


@dataclass
class RandomForestDetector(TreeDetector):
    def _score(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


@dataclass
class KeywordRuleDetector(Detector):
    """SIEM-style baseline: alert if the session contains any template matching a regex."""

    matched_columns: list[str] = field(default_factory=list)

    def _score(self, X: np.ndarray) -> np.ndarray:
        idx = [self.feature_names.index(c) for c in self.matched_columns]
        if not idx:
            return np.zeros(len(X))
        return (X[:, idx].sum(axis=1) > 0).astype(float)


def fit_isolation_forest(
    X_train: pd.DataFrame, alert_rate: float = 0.03, n_estimators: int = 200, seed: int = 42
) -> IsolationForestDetector:
    """Unsupervised: no labels are used.

    ``alert_rate`` is an operational choice, not a property of the data: it is the share of
    sessions the SOC is willing to look at. The threshold is set so that this share of
    *training* sessions would have raised an alert.
    """
    model = IsolationForest(
        n_estimators=n_estimators, contamination="auto", random_state=seed, n_jobs=-1
    )
    X = X_train.to_numpy()
    model.fit(X)
    threshold = float(np.quantile(-model.score_samples(X), 1 - alert_rate))
    return IsolationForestDetector(
        name="isolation_forest",
        feature_names=list(X_train.columns),
        threshold=threshold,
        params={"alert_rate": alert_rate, "n_estimators": n_estimators},
        model=model,
    )


def fit_random_forest(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_estimators: int = 200,
    val_frac: float = 0.15,
    seed: int = 42,
) -> RandomForestDetector:
    """Supervised model with a threshold tuned for F1 on the most recent training sessions.

    ``X_train`` must be in chronological order: its last ``val_frac`` is the validation
    window for the threshold, then the model is refit on the whole training set.
    """

    def make() -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )

    X = X_train.to_numpy()
    y = np.asarray(y_train)
    n_val = int(len(X) * val_frac)
    threshold = 0.5
    if n_val and y[:-n_val].any() and y[-n_val:].any():
        probe = make().fit(X[:-n_val], y[:-n_val])
        threshold = best_f1_threshold(y[-n_val:], probe.predict_proba(X[-n_val:])[:, 1])

    return RandomForestDetector(
        name="random_forest",
        feature_names=list(X_train.columns),
        threshold=threshold,
        params={"n_estimators": n_estimators, "val_frac": val_frac},
        model=make().fit(X, y),
    )


def fit_keyword_rule(
    feature_names: list[str], templates: pd.DataFrame, pattern: str = DEFAULT_RULE
) -> KeywordRuleDetector:
    rx = re.compile(pattern, re.IGNORECASE)
    matching = {
        f"T{tid}"
        for tid, text in zip(templates["template_id"], templates["template"], strict=True)
        if rx.search(text)
    }
    return KeywordRuleDetector(
        name="keyword_rule",
        feature_names=list(feature_names),
        threshold=0.5,
        params={"pattern": pattern},
        matched_columns=[c for c in feature_names if c in matching],
    )


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if not len(thresholds):
        return 0.5
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    # precision/recall have one element more than thresholds
    return float(thresholds[int(np.argmax(f1[:-1]))])
