import pandas as pd

from loganomaly.report import build_report, describe_signature, normal_cycle, signatures
from loganomaly.workspace import Workspace


def test_signatures_ignore_non_template_features() -> None:
    X = pd.DataFrame({"T1": [1, 0], "T2": [2, 1], "duration_s": [5.0, 0.0]}, index=["a", "b"])
    assert signatures(X).to_dict() == {"a": ("T1", "T2"), "b": ("T2",)}


def test_signature_is_described_relative_to_normal_cycle() -> None:
    X = pd.DataFrame({"T1": [1, 1, 1], "T2": [3, 3, 0], "T3": [0, 0, 1]}, index=list("abc"))
    is_normal = pd.Series([True, True, False], index=list("abc"))
    cycle = normal_cycle(X, is_normal)
    assert cycle == {"T1", "T2"}
    labels = {"T1": "alloc", "T2": "received", "T3": "exception"}
    text = describe_signature(("T1", "T3"), cycle, labels)
    assert text == "**missing:** `received`<br>**extra:** `exception`"
    assert describe_signature(("T1", "T2"), cycle, labels) == "normal cycle, only counts differ"


def test_report_contains_all_sections(trained_artifacts) -> None:
    paths, metrics = trained_artifacts
    text = build_report(Workspace.open(paths.root))
    assert text.startswith("## Results")
    assert "What the keyword rule misses" in text
    for name in metrics["models"]:
        m = metrics["models"][name]
        assert f"{m['f1']:.3f}" in text
