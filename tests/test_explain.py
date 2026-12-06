import numpy as np
import pandas as pd
import pytest

from loganomaly.explain import SessionExplainer, typical_values
from loganomaly.features import feature_labels
from loganomaly.models import Detector


def _load(paths):
    X = pd.read_parquet(paths.features).set_index("block_id")
    sessions = pd.read_parquet(paths.sessions).set_index("block_id")
    templates = pd.read_csv(paths.templates)
    return X, sessions, templates


def test_rf_shap_is_additive_and_points_to_anomaly(trained_artifacts, synthetic_dataset) -> None:
    paths, _ = trained_artifacts
    X, sessions, templates = _load(paths)
    det = Detector.load(paths.models_dir / "random_forest.joblib")
    train = sessions["split"] == "train"
    exp = SessionExplainer(
        det,
        typical_values(X[train], sessions.loc[train, "label"]),
        feature_labels(list(X.columns), templates),
    )
    _, _, kinds = synthetic_dataset
    blk = next(b for b in sessions.index if kinds[b] == "write_exception")
    contrib = exp.contributions(X.loc[[blk]])
    base = np.ravel(exp._explainer.expected_value)[-1]
    # SHAP is additive: base value + contributions == model output
    assert contrib.loc[blk].sum() + base == pytest.approx(det.score(X.loc[[blk]])[0], abs=1e-6)

    drivers = exp.explain(X.loc[[blk]], k=3)[blk]
    assert drivers and all(d.contribution > 0 for d in drivers)
    assert drivers == sorted(drivers, key=lambda d: -d.contribution)


def test_isolation_forest_sign_is_flipped(trained_artifacts) -> None:
    paths, _ = trained_artifacts
    X, _, templates = _load(paths)
    det = Detector.load(paths.models_dir / "isolation_forest.joblib")
    exp = SessionExplainer(det, typical_values(X), feature_labels(list(X.columns), templates))
    scores = det.score(X)
    hi, lo = X.index[np.argmax(scores)], X.index[np.argmin(scores)]
    contrib = exp.contributions(X.loc[[hi, lo]]).sum(axis=1)
    assert contrib[hi] > contrib[lo]  # more anomalous session -> larger positive total
