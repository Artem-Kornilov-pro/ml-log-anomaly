from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.mark.parametrize("model", ["random_forest", "isolation_forest"])
def test_dashboard_renders_without_errors(trained_artifacts, monkeypatch, model) -> None:
    paths, _ = trained_artifacts
    monkeypatch.setenv("LOGANOMALY_ARTIFACTS", str(paths.root))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.sidebar.radio[0].set_value(model).run()
    assert not at.exception
    assert any(m.label == "Precision" for m in at.metric)
    assert any("Incident" in m.value for m in at.markdown)


def test_dashboard_reports_missing_artifacts(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LOGANOMALY_ARTIFACTS", str(tmp_path))
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    assert at.error and "loganomaly demo" in at.error[0].value
