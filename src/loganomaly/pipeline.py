"""Pipeline stages. Each stage reads and writes files under one artifacts directory."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from loganomaly.config import ArtifactPaths
from loganomaly.data.hdfs import find_labels, load_labels
from loganomaly.parsing import TemplateParser
from loganomaly.sessions import build_events, build_sessions, template_stats

log = logging.getLogger(__name__)


def run_parse(
    log_path: Path,
    out: ArtifactPaths,
    labels_path: Path | None = None,
    sample_frac: float = 1.0,
    test_frac: float = 0.2,
    sim_threshold: float = 0.5,
) -> None:
    out.ensure()
    labels_path = labels_path or find_labels(log_path)
    if labels_path is None:
        raise FileNotFoundError(
            f"anomaly_label.csv not found next to {log_path}; pass --labels explicitly"
        )

    started = time.perf_counter()
    parser = TemplateParser(sim_threshold=sim_threshold)
    events = build_events(log_path, parser, sample_frac=sample_frac)
    sessions = build_sessions(events, load_labels(labels_path), test_frac=test_frac)
    events = events[events["block_id"].isin(sessions["block_id"])]
    templates = template_stats(events, parser.templates())

    events.to_parquet(out.events, index=False)
    sessions.to_parquet(out.sessions, index=False)
    templates.to_csv(out.templates, index=False)
    log.info(
        "parse: %s events, %s sessions (%.2f%% anomalous), %d templates in %.1fs",
        f"{len(events):,}",
        f"{len(sessions):,}",
        100 * sessions["label"].mean(),
        len(templates),
        time.perf_counter() - started,
    )
