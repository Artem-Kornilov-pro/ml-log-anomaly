import pandas as pd

from loganomaly.cli import main
from loganomaly.config import ArtifactPaths


def test_parse_cli_end_to_end(synthetic_dataset, tmp_path) -> None:
    log_path, _, kinds = synthetic_dataset
    out = ArtifactPaths(tmp_path / "artifacts")
    main(["parse", "--log", str(log_path), "--out", str(out.root), "--test-frac", "0.25"])

    sessions = pd.read_parquet(out.sessions)
    events = pd.read_parquet(out.events)
    templates = pd.read_csv(out.templates)

    assert len(sessions) == len(kinds)
    assert set(sessions["block_id"]) == set(kinds)
    expected = {b: int(k != "normal") for b, k in kinds.items()}
    assert sessions.set_index("block_id")["label"].to_dict() == expected

    # Chronological split: every train session starts before every test session.
    train = sessions[sessions["split"] == "train"]
    test = sessions[sessions["split"] == "test"]
    assert len(test) == round(len(sessions) * 0.25)
    assert train["first_line"].max() < test["first_line"].min()

    assert events["template_id"].isin(templates["template_id"]).all()
    assert templates["count"].sum() == len(events)
    assert (sessions["n_events"].sum()) == len(events)


def test_parse_sampling_keeps_whole_sessions(synthetic_dataset, tmp_path) -> None:
    log_path, _, _ = synthetic_dataset
    full, sampled = ArtifactPaths(tmp_path / "full"), ArtifactPaths(tmp_path / "sampled")
    main(["parse", "--log", str(log_path), "--out", str(full.root)])
    main(["parse", "--log", str(log_path), "--out", str(sampled.root), "--sample-frac", "0.3"])

    f = pd.read_parquet(full.sessions).set_index("block_id")["n_events"]
    s = pd.read_parquet(sampled.sessions).set_index("block_id")["n_events"]
    assert 0 < len(s) < len(f)
    assert (f.loc[s.index] == s).all()
