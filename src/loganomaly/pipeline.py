"""Pipeline stages. Each stage reads and writes files under one artifacts directory."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pandas as pd

from loganomaly.config import ArtifactPaths
from loganomaly.data.hdfs import find_labels, load_labels
from loganomaly.evaluate import detection_metrics
from loganomaly.features import build_features
from loganomaly.models import fit_isolation_forest, fit_keyword_rule, fit_random_forest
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


def run_train(
    out: ArtifactPaths, alert_rate: float = 0.03, n_estimators: int = 200, seed: int = 42
) -> dict:
    """Build features, fit the three detectors, score every session, evaluate on test."""
    started = time.perf_counter()
    events = pd.read_parquet(out.events)
    sessions = pd.read_parquet(out.sessions)
    templates = pd.read_csv(out.templates)

    X = build_features(events, sessions)
    X.reset_index().to_parquet(out.features, index=False)
    is_train = (sessions["split"] == "train").to_numpy()
    is_test = ~is_train
    y = sessions["label"].to_numpy()

    detectors = [
        fit_isolation_forest(
            X[is_train], alert_rate=alert_rate, n_estimators=n_estimators, seed=seed
        ),
        fit_random_forest(X[is_train], y[is_train], n_estimators=n_estimators, seed=seed),
        fit_keyword_rule(list(X.columns), templates),
    ]

    scores = sessions[["block_id", "split", "label"]].copy()
    metrics: dict = {
        "dataset": {
            "sessions": len(sessions),
            "train_sessions": int(is_train.sum()),
            "test_sessions": int(is_test.sum()),
            "test_anomaly_rate": float(y[is_test].mean()) if is_test.any() else None,
            "templates": len(templates),
            "features": X.shape[1],
        },
        "models": {},
    }
    for det in detectors:
        s = det.score(X)
        scores[f"{det.name}_score"] = s
        scores[f"{det.name}_alert"] = (s >= det.threshold).astype("int8")
        det.save(out.models_dir)
        metrics["models"][det.name] = {
            "threshold": det.threshold,
            "params": det.params,
            **detection_metrics(y[is_test], s[is_test], s[is_test] >= det.threshold),
        }

    scores.to_parquet(out.scores, index=False)
    out.metrics.write_text(json.dumps(metrics, indent=2))
    log.info("train: done in %.1fs\n%s", time.perf_counter() - started, format_metrics(metrics))
    return metrics


def format_metrics(metrics: dict) -> str:
    header = f"{'model':<18}{'precision':>10}{'recall':>8}{'f1':>8}{'pr_auc':>8}{'alerts':>8}"
    rows = [header]
    for name, m in metrics["models"].items():
        pr_auc = f"{m['pr_auc']:.3f}" if m["pr_auc"] is not None else "-"
        rows.append(
            f"{name:<18}{m['precision']:>10.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}"
            f"{pr_auc:>8}{m['alerts']:>8}"
        )
    return "\n".join(rows)


def run_demo(out: ArtifactPaths, n_blocks: int = 5000, seed: int = 7) -> dict:
    """Synthetic data -> parse -> train. Marks the metrics as synthetic for the UI."""
    from loganomaly.data.synthetic import generate

    data = out.root / "data"
    generate(data / "HDFS.log", data / "anomaly_label.csv", n_blocks=n_blocks, seed=seed)
    run_parse(data / "HDFS.log", out)
    metrics = run_train(out, seed=seed)
    metrics["dataset"]["synthetic"] = True
    out.metrics.write_text(json.dumps(metrics, indent=2))
    return metrics
