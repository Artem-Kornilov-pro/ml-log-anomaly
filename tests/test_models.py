import json

import numpy as np
import pandas as pd
import pytest

from loganomaly.evaluate import detection_metrics
from loganomaly.models import Detector, best_f1_threshold, fit_keyword_rule


def test_best_f1_threshold_separates_perfectly() -> None:
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    t = best_f1_threshold(y, s)
    assert 0.3 < t <= 0.8


def test_detection_metrics_counts() -> None:
    m = detection_metrics(
        np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1]), np.array([1, 0, 1, 0])
    )
    assert (m["tp"], m["fp"], m["fn"], m["alerts"]) == (1, 1, 1, 2)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)


def test_keyword_rule_matches_templates() -> None:
    templates = pd.DataFrame(
        {"template_id": [1, 2], "template": ["Received block <BLK>", "writeBlock got Exception"]}
    )
    det = fit_keyword_rule(["T1", "T2", "duration_s"], templates)
    X = pd.DataFrame({"T1": [3, 3], "T2": [0, 1], "duration_s": [1.0, 1.0]})
    assert det.predict(X).tolist() == [0, 1]


def test_train_writes_artifacts(trained_artifacts) -> None:
    paths, metrics = trained_artifacts
    assert json.loads(paths.metrics.read_text()) == metrics
    scores = pd.read_parquet(paths.scores)
    for name in ("isolation_forest", "random_forest", "keyword_rule"):
        assert f"{name}_score" in scores
        assert (paths.models_dir / f"{name}.joblib").exists()
    assert set(metrics["models"]) == {"isolation_forest", "random_forest", "keyword_rule"}


def test_models_beat_chance_on_synthetic(trained_artifacts) -> None:
    _, metrics = trained_artifacts
    rate = metrics["dataset"]["test_anomaly_rate"]
    assert metrics["models"]["random_forest"]["pr_auc"] > 0.9
    assert metrics["models"]["isolation_forest"]["pr_auc"] > 3 * rate


def test_saved_detector_roundtrip(trained_artifacts) -> None:
    paths, _ = trained_artifacts
    X = pd.read_parquet(paths.features).set_index("block_id")
    det = Detector.load(paths.models_dir / "random_forest.joblib")
    scores = pd.read_parquet(paths.scores)
    np.testing.assert_allclose(det.score(X), scores["random_forest_score"].to_numpy())
