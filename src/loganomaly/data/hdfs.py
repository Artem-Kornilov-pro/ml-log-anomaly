"""Reader for the Loghub HDFS_v1 dataset.

Line format::

    081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38 ...

A session is one HDFS block: every line that mentions ``blk_<id>`` belongs to that block's
session. Ground-truth labels are given per block in ``anomaly_label.csv``.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HEADER_RE = re.compile(
    r"^(?P<date>\d{6})\s+(?P<time>\d{6})\s+(?P<pid>\d+)\s+(?P<level>[A-Z]+)\s+"
    r"(?P<component>[^:\s]+):\s?(?P<content>.*)$"
)
BLOCK_RE = re.compile(r"blk_-?\d+")

_SAMPLE_BUCKETS = 10_000


@dataclass(frozen=True, slots=True)
class LogRecord:
    line_no: int
    date: str
    time: str
    pid: int
    level: str
    component: str
    content: str
    block_ids: tuple[str, ...]


def parse_line(line: str, line_no: int) -> LogRecord | None:
    """Parse one raw HDFS line. Returns ``None`` for lines that do not match the format."""
    match = HEADER_RE.match(line.rstrip("\n"))
    if match is None:
        return None
    content = match["content"]
    return LogRecord(
        line_no=line_no,
        date=match["date"],
        time=match["time"],
        pid=int(match["pid"]),
        level=match["level"],
        component=match["component"],
        content=content,
        block_ids=extract_block_ids(content),
    )


def extract_block_ids(text: str) -> tuple[str, ...]:
    """Unique block ids in order of appearance."""
    return tuple(dict.fromkeys(BLOCK_RE.findall(text)))


def is_sampled(block_id: str, frac: float) -> bool:
    """Deterministic, hash-based block sampling: the same block is always in or out."""
    if frac >= 1.0:
        return True
    bucket = zlib.crc32(block_id.encode()) % _SAMPLE_BUCKETS
    return bucket < frac * _SAMPLE_BUCKETS


def iter_records(path: Path, sample_frac: float = 1.0) -> Iterator[LogRecord]:
    """Yield records that mention at least one sampled block.

    ``block_ids`` of the yielded record is restricted to sampled blocks.
    """
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh):
            # Cheap pre-filter: most of the cost is in the regex, skip block-less lines early.
            if "blk_" not in line:
                continue
            record = parse_line(line, line_no)
            if record is None or not record.block_ids:
                continue
            kept = tuple(b for b in record.block_ids if is_sampled(b, sample_frac))
            if not kept:
                continue
            if kept != record.block_ids:
                record = LogRecord(**{**_asdict(record), "block_ids": kept})
            yield record


def _asdict(record: LogRecord) -> dict:
    return {name: getattr(record, name) for name in record.__slots__}


def load_labels(path: Path) -> pd.Series:
    """Load ``anomaly_label.csv`` into a ``block_id -> {0, 1}`` series (1 = anomaly)."""
    df = pd.read_csv(path)
    labels = df["Label"].str.strip().str.lower().map({"anomaly": 1, "normal": 0})
    if labels.isna().any():
        bad = df.loc[labels.isna(), "Label"].unique()[:5]
        raise ValueError(f"Unexpected label values in {path}: {bad}")
    return pd.Series(labels.astype("int8").to_numpy(), index=df["BlockId"], name="label")


def find_labels(log_path: Path) -> Path | None:
    """Locate ``anomaly_label.csv`` next to the log, as laid out in the Loghub archive."""
    for candidate in (
        log_path.parent / "anomaly_label.csv",
        log_path.parent / "preprocessed" / "anomaly_label.csv",
    ):
        if candidate.exists():
            return candidate
    return None
