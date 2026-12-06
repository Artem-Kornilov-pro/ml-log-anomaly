"""Build the event table, the session table and the chronological train/test split."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from loganomaly.data.hdfs import iter_records
from loganomaly.parsing import TemplateParser

log = logging.getLogger(__name__)

_CHUNK = 500_000
_STR = pd.StringDtype("pyarrow")


def build_events(log_path: Path, parser: TemplateParser, sample_frac: float = 1.0) -> pd.DataFrame:
    """One row per (log line, block) pair, with the mined template id."""
    chunks: list[pd.DataFrame] = []
    buf: dict[str, list] = _empty_buffer()

    for n, record in enumerate(iter_records(log_path, sample_frac), start=1):
        template_id = parser.add(record.content)
        for block_id in record.block_ids:
            buf["line_no"].append(record.line_no)
            buf["block_id"].append(block_id)
            buf["ts"].append(record.date + record.time)
            buf["pid"].append(record.pid)
            buf["level"].append(record.level)
            buf["component"].append(record.component)
            buf["content"].append(record.content)
            buf["template_id"].append(template_id)
        if len(buf["line_no"]) >= _CHUNK:
            chunks.append(_to_frame(buf))
            buf = _empty_buffer()
        if n % 1_000_000 == 0:
            log.info("parsed %s lines", f"{n:,}")
    if buf["line_no"] or not chunks:
        chunks.append(_to_frame(buf))

    events = pd.concat(chunks, ignore_index=True)
    for col in ("level", "component"):
        events[col] = events[col].astype("category")
    return events


def _empty_buffer() -> dict[str, list]:
    cols = ("line_no", "block_id", "ts", "pid", "level", "component", "content", "template_id")
    return {c: [] for c in cols}


def _to_frame(buf: dict[str, list]) -> pd.DataFrame:
    df = pd.DataFrame(buf)
    df["line_no"] = df["line_no"].astype("int64")
    df["pid"] = df["pid"].astype("int32")
    df["template_id"] = df["template_id"].astype("int32")
    df["ts"] = pd.to_datetime(df["ts"], format="%y%m%d%H%M%S")
    for col in ("block_id", "content"):
        df[col] = df[col].astype(_STR)
    return df


def build_sessions(
    events: pd.DataFrame, labels: pd.Series | None = None, test_frac: float = 0.2
) -> pd.DataFrame:
    """Aggregate events per block and assign a chronological split.

    The split is by session start, so the model never trains on sessions that begin after
    any test session: the same constraint a detector has in production.
    """
    sessions = (
        events.groupby("block_id", observed=True)
        .agg(
            start=("ts", "min"),
            end=("ts", "max"),
            first_line=("line_no", "min"),
            n_events=("line_no", "size"),
            n_templates=("template_id", "nunique"),
        )
        .reset_index()
    )
    sessions["duration_s"] = (sessions["end"] - sessions["start"]).dt.total_seconds()

    if labels is not None:
        sessions["label"] = sessions["block_id"].map(labels)
        missing = int(sessions["label"].isna().sum())
        if missing:
            log.warning("%d sessions have no label and are dropped", missing)
            sessions = sessions.dropna(subset=["label"])
        sessions["label"] = sessions["label"].astype("int8")

    sessions = sessions.sort_values("first_line").reset_index(drop=True)
    n_test = round(len(sessions) * test_frac)
    split = np.full(len(sessions), "train", dtype=object)
    if n_test:
        split[len(sessions) - n_test :] = "test"
    sessions["split"] = pd.Categorical(split, categories=["train", "test"])
    return sessions


def template_stats(events: pd.DataFrame, templates: pd.DataFrame) -> pd.DataFrame:
    counts = events.groupby("template_id").size().rename("count")
    out = templates.merge(counts, left_on="template_id", right_index=True, how="left")
    out["count"] = out["count"].fillna(0).astype("int64")
    return out
