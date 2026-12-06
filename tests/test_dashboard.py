from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _app(timeout: int = 60) -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=timeout)


@pytest.mark.parametrize("model", ["random_forest", "isolation_forest"])
def test_overview_renders_for_each_detector(trained_artifacts, monkeypatch, model) -> None:
    paths, _ = trained_artifacts
    monkeypatch.setenv("LOGANOMALY_ARTIFACTS", str(paths.root))
    at = _app().run()
    at.segmented_control(key="model").set_value(model).run()
    assert not at.exception
    assert any(m.label == "Precision" for m in at.metric)


@pytest.mark.parametrize("model", ["random_forest", "isolation_forest"])
def test_triage_tab_shows_incident(trained_artifacts, monkeypatch, model) -> None:
    paths, _ = trained_artifacts
    monkeypatch.setenv("LOGANOMALY_ARTIFACTS", str(paths.root))
    at = _app()
    at.session_state["tab"] = "Triage"
    at.session_state["model"] = model
    at.run()
    assert not at.exception
    assert any("Incident" in h.value for h in at.subheader)
    # severity badge carries icon + text + color, never color alone
    assert any("-badge[:material/" in m.value for m in at.markdown)
    assert any(b.label == "Export JSON" for b in at.get("download_button"))


def test_missing_artifacts_are_reported(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LOGANOMALY_ARTIFACTS", str(tmp_path))
    at = _app(30).run()
    assert not at.exception
    assert at.error and "loganomaly demo" in at.error[0].value


def test_builds_synthetic_demo_without_artifacts(tmp_path, monkeypatch) -> None:
    """The Streamlit Community Cloud path: no artifacts, nothing configured."""
    monkeypatch.delenv("LOGANOMALY_ARTIFACTS", raising=False)
    monkeypatch.setenv("LOGANOMALY_DEMO_DIR", str(tmp_path / "demo"))
    monkeypatch.chdir(tmp_path)
    at = _app(120).run()
    assert not at.exception
    assert (tmp_path / "demo" / "metrics.json").exists()
    assert any("synthetic" in w.value.lower() for w in at.warning)
