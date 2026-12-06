from pathlib import Path

import pytest

from loganomaly.data.synthetic import generate


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, dict]:
    root = tmp_path_factory.mktemp("synthetic")
    log_path, labels_path = root / "HDFS.log", root / "anomaly_label.csv"
    kinds = generate(log_path, labels_path, n_blocks=1500, anomaly_rate=0.05, seed=1)
    return log_path, labels_path, kinds


@pytest.fixture(scope="session")
def trained_artifacts(synthetic_dataset, tmp_path_factory: pytest.TempPathFactory):
    """Parse + train once for every test that needs fitted models."""
    from loganomaly.config import ArtifactPaths
    from loganomaly.pipeline import run_parse, run_train

    log_path, _, _ = synthetic_dataset
    paths = ArtifactPaths(tmp_path_factory.mktemp("artifacts"))
    run_parse(log_path, paths, test_frac=0.3)
    metrics = run_train(paths, n_estimators=50)
    return paths, metrics
