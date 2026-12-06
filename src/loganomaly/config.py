"""Artifact layout shared by the CLI, the pipeline stages and the dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArtifactPaths:
    """Locations of every file the pipeline produces inside one output directory."""

    root: Path

    @property
    def events(self) -> Path:
        return self.root / "events.parquet"

    @property
    def sessions(self) -> Path:
        return self.root / "sessions.parquet"

    @property
    def templates(self) -> Path:
        return self.root / "templates.csv"

    @property
    def features(self) -> Path:
        return self.root / "features.parquet"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def scores(self) -> Path:
        return self.root / "scores.parquet"

    @property
    def metrics(self) -> Path:
        return self.root / "metrics.json"

    def ensure(self) -> ArtifactPaths:
        self.root.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        return self
