import pandas as pd
import pytest

from loganomaly.workspace import EXPLAINABLE, Workspace


@pytest.fixture(scope="module")
def ws(trained_artifacts) -> Workspace:
    paths, _ = trained_artifacts
    return Workspace.open(paths.root)


def test_open_missing_dir_fails(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="run the pipeline"):
        Workspace.open(tmp_path)


@pytest.mark.parametrize("model", EXPLAINABLE)
def test_triage_queue_sorted_and_enriched(ws, model) -> None:
    q = ws.triage_queue(model, split="test", limit=50)
    assert not q.empty
    assert q["score"].is_monotonic_decreasing
    assert set(q["severity"]) <= {"info", "low", "medium", "high", "critical"}
    assert (ws.scores.loc[q["block_id"], "split"] == "test").all()


def test_incident_matches_scores(ws) -> None:
    blk = ws.scores.sort_values("random_forest_score").index[-1]
    inc = ws.incident("random_forest", blk)
    assert inc.score == pytest.approx(ws.scores.at[blk, "random_forest_score"])
    assert inc.alert


def test_template_profile(ws) -> None:
    prof = ws.template_profile()
    assert {"template", "in_normal", "in_anomalous", "lift"} <= set(prof.columns)
    assert prof["lift"].is_monotonic_decreasing
    assert pd.api.types.is_float_dtype(prof["in_normal"])


def test_session_events_are_complete_and_ordered(ws) -> None:
    for blk in ws.sessions.index[:50]:
        lines = ws.session_events(blk)
        assert (lines["block_id"] == blk).all()
        assert lines["line_no"].is_monotonic_increasing
        assert len(lines) == ws.sessions.at[blk, "n_events"]
