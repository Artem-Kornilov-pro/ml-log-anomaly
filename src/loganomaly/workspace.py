"""Read-side API over pipeline artifacts, used by the dashboard (and handy in notebooks).

Keeps all data logic out of the Streamlit script so it can be unit tested.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import pandas as pd

from loganomaly.config import ArtifactPaths
from loganomaly.enrich import Incident, Rule, build_incident, load_rules
from loganomaly.explain import SessionExplainer, typical_values
from loganomaly.features import feature_labels
from loganomaly.models import Detector, TreeDetector

EXPLAINABLE = ("random_forest", "isolation_forest")


@dataclass
class Workspace:
    paths: ArtifactPaths
    rules: list[Rule] = field(default_factory=load_rules)
    _detectors: dict[str, Detector] = field(default_factory=dict, init=False, repr=False)
    _explainers: dict[str, SessionExplainer] = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def open(cls, root: Path | str) -> Workspace:
        paths = ArtifactPaths(Path(root))
        missing = [p.name for p in (paths.sessions, paths.scores, paths.metrics) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{root} is missing {missing}; run the pipeline first")
        return cls(paths)

    # --- raw artifacts ----------------------------------------------------------------------
    @cached_property
    def sessions(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.sessions).set_index("block_id", drop=False)

    @cached_property
    def events(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.events)

    @cached_property
    def events_by_block(self) -> dict[str, pd.DataFrame]:
        return {
            blk: df.sort_values("line_no")
            for blk, df in self.events.groupby("block_id", observed=True)
        }

    @cached_property
    def templates(self) -> pd.DataFrame:
        return pd.read_csv(self.paths.templates)

    @cached_property
    def features(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.features).set_index("block_id")

    @cached_property
    def scores(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.scores).set_index("block_id", drop=False)

    @cached_property
    def metrics(self) -> dict:
        return json.loads(self.paths.metrics.read_text())

    @cached_property
    def feature_labels(self) -> dict[str, str]:
        return feature_labels(list(self.features.columns), self.templates)

    # --- models -----------------------------------------------------------------------------
    def detector(self, name: str) -> Detector:
        return self._detectors.setdefault(
            name, Detector.load(self.paths.models_dir / f"{name}.joblib")
        )

    @cached_property
    def typical(self) -> pd.Series:
        """Label-free baseline: median feature values over training sessions."""
        return typical_values(self.features[self.sessions["split"] == "train"])

    def explainer(self, name: str) -> SessionExplainer:
        if name not in self._explainers:
            det = self.detector(name)
            if not isinstance(det, TreeDetector):
                raise TypeError(f"{name} cannot be explained with SHAP")
            self._explainers[name] = SessionExplainer(det, self.typical, self.feature_labels)
        return self._explainers[name]

    # --- analyst views ----------------------------------------------------------------------
    def incident(self, model: str, block_id: str, k: int = 5) -> Incident:
        drivers = self.explainer(model).explain(self.features.loc[[block_id]], k=k)[block_id]
        return build_incident(
            self.sessions.loc[block_id],
            self.events_by_block[block_id],
            self.templates,
            model=model,
            score=float(self.scores.at[block_id, f"{model}_score"]),
            threshold=self.detector(model).threshold,
            drivers=drivers,
            rules=self.rules,
        )

    def triage_queue(
        self, model: str, split: str | None = "test", limit: int = 200
    ) -> pd.DataFrame:
        """Alerted sessions, highest score first, enriched with severity and category."""
        sc = self.scores
        mask = sc[f"{model}_alert"] == 1
        if split:
            mask &= sc["split"] == split
        top = sc[mask].sort_values(f"{model}_score", ascending=False).head(limit)
        if top.empty:
            return pd.DataFrame(
                columns=[
                    "block_id",
                    "severity",
                    "category",
                    "score",
                    "start",
                    "n_events",
                    "keyword_rule",
                    "label",
                ]
            )

        explainer = self.explainer(model)
        X = self.features.loc[top.index]
        all_drivers = explainer.explain(X, k=5)
        rows = []
        for blk in top.index:
            inc = build_incident(
                self.sessions.loc[blk],
                self.events_by_block[blk],
                self.templates,
                model=model,
                score=float(top.at[blk, f"{model}_score"]),
                threshold=explainer.detector.threshold,
                drivers=all_drivers[blk],
                rules=self.rules,
            )
            rows.append(
                {
                    "block_id": blk,
                    "severity": inc.severity,
                    "category": inc.categories[0] if inc.categories else "",
                    "score": inc.score,
                    "start": self.sessions.at[blk, "start"],
                    "n_events": inc.n_events,
                    "keyword_rule": bool(top.at[blk, "keyword_rule_alert"]),
                    "label": int(top.at[blk, "label"]),
                }
            )
        return pd.DataFrame(rows)

    def template_profile(self) -> pd.DataFrame:
        """For each template: share of normal vs anomalous sessions that contain it."""
        X = self.features[[c for c in self.features.columns if c.startswith("T")]] > 0
        y = self.sessions.loc[X.index, "label"]
        normal = X[y.to_numpy() == 0].mean()
        anomalous = X[y.to_numpy() == 1].mean()
        out = pd.DataFrame(
            {
                "feature": X.columns,
                "template": [self.feature_labels[c] for c in X.columns],
                "in_normal": normal.to_numpy(),
                "in_anomalous": anomalous.to_numpy(),
            }
        )
        out["lift"] = out["in_anomalous"] / out["in_normal"].clip(lower=1e-4)
        counts = self.templates.set_index("template_id")["count"]
        out["occurrences"] = [int(counts.get(int(c[1:]), 0)) for c in X.columns]
        return out.sort_values("lift", ascending=False).reset_index(drop=True)
