from pathlib import Path

import pytest

from loganomaly.data.synthetic import generate


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, dict]:
    root = tmp_path_factory.mktemp("synthetic")
    log_path, labels_path = root / "HDFS.log", root / "anomaly_label.csv"
    kinds = generate(log_path, labels_path, n_blocks=1500, anomaly_rate=0.05, seed=1)
    return log_path, labels_path, kinds
