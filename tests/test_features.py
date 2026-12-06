import pandas as pd

from loganomaly.features import build_features, feature_labels


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "block_id": ["b1", "b1", "b1", "b2"],
            "template_id": [1, 1, 2, 2],
        }
    )


def test_build_features_counts_templates_in_session_order() -> None:
    sessions = pd.DataFrame({"block_id": ["b2", "b1", "b3"], "duration_s": [1.0, 2.0, 0.0]})
    X = build_features(_events(), sessions)
    assert list(X.index) == ["b2", "b1", "b3"]
    assert X.loc["b1", "T1"] == 2
    assert X.loc["b1", "T2"] == 1
    assert X.loc["b2", "T1"] == 0
    assert (X.loc["b3"] == 0).all()  # session without events of known templates
    assert X.loc["b1", "duration_s"] == 2.0


def test_feature_labels_resolve_templates() -> None:
    templates = pd.DataFrame({"template_id": [1], "template": ["Deleting block <BLK>"]})
    labels = feature_labels(["T1", "duration_s", "T99"], templates)
    assert labels == {
        "T1": "Deleting block <BLK>",
        "duration_s": "Session duration, seconds",
        "T99": "T99",
    }
