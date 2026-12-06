"""Rule-based enrichment: turn a scored session into an incident card for a SOC analyst."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from loganomaly.explain import Driver

SEVERITIES = ("info", "low", "medium", "high", "critical")
DEFAULT_RULES = Path(__file__).resolve().parent / "resources" / "enrichment_rules.yaml"


@dataclass(frozen=True)
class Rule:
    id: str
    pattern: re.Pattern[str]
    category: str
    severity: str
    description: str = ""
    actions: tuple[str, ...] = ()
    mitre: dict | None = None
    source: str = ""

    def matches(self, text: str) -> bool:
        return self.pattern.search(text) is not None


def load_rules(path: Path = DEFAULT_RULES) -> list[Rule]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    rules = []
    for item in raw.get("rules", []):
        severity = item.get("severity", "medium")
        if severity not in SEVERITIES:
            raise ValueError(f"rule {item.get('id')}: unknown severity {severity!r}")
        rules.append(
            Rule(
                id=item["id"],
                pattern=re.compile(item["pattern"], re.IGNORECASE),
                category=item["category"],
                severity=severity,
                description=item.get("description", ""),
                actions=tuple(item.get("actions", ())),
                mitre=item.get("mitre"),
                source=item.get("source", ""),
            )
        )
    return rules


@dataclass
class Incident:
    incident_id: str
    entity: dict
    first_seen: str
    last_seen: str
    duration_s: float
    n_events: int
    model: str
    score: float
    threshold: float
    alert: bool
    severity: str
    categories: list[str]
    summary: str
    drivers: list[dict]
    matched_rules: list[dict]
    recommended_actions: list[str]
    mitre: list[dict]
    evidence: list[dict] = field(default_factory=list)
    ground_truth: int | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def build_incident(
    session: pd.Series,
    events: pd.DataFrame,
    templates: pd.DataFrame,
    *,
    model: str,
    score: float,
    threshold: float,
    drivers: list[Driver],
    rules: list[Rule],
    max_evidence: int = 10,
) -> Incident:
    """Assemble an incident card.

    ``events`` are the session's own log lines; ``drivers`` come from SHAP. Rules are matched
    against every template present in the session.
    """
    template_text = dict(zip(templates["template_id"], templates["template"], strict=True))
    present = events["template_id"].unique().tolist()
    matched = [
        (rule, tid) for rule in rules for tid in present if rule.matches(template_text.get(tid, ""))
    ]
    unique_rules = list(dict.fromkeys(rule for rule, _ in matched))

    alert = score >= threshold
    if unique_rules:
        severity = max((r.severity for r in unique_rules), key=SEVERITIES.index)
        categories = [r.category for r in unique_rules]
    else:
        # The interesting case for ML: the model flags something no rule describes.
        severity = "medium" if alert else "info"
        categories = ["Unusual behaviour (no known pattern)"] if alert else []
    missing = [d for d in drivers if d.is_template and d.value < d.typical]
    if missing and alert:
        categories.append("Missing expected events")

    actions = list(dict.fromkeys(a for r in unique_rules for a in r.actions))
    if missing and alert:
        actions.append(
            "Check why expected steps did not happen: "
            + "; ".join(d.describe() for d in missing[:3])
        )

    driver_ids = {int(d.feature[1:]) for d in drivers if d.is_template}
    rule_tids = {tid for _, tid in matched}
    highlight = events["template_id"].isin(driver_ids | rule_tids)
    evidence_rows = events[highlight].head(max_evidence)

    block_id = str(session["block_id"])
    return Incident(
        incident_id="LA-" + hashlib.sha1(f"{model}:{block_id}".encode()).hexdigest()[:10].upper(),
        entity={"type": "hdfs_block", "id": block_id},
        first_seen=str(session["start"]),
        last_seen=str(session["end"]),
        duration_s=float(session["duration_s"]),
        n_events=int(session["n_events"]),
        model=model,
        score=float(score),
        threshold=float(threshold),
        alert=bool(alert),
        severity=severity,
        categories=categories,
        summary=_summary(block_id, alert, severity, categories, drivers),
        drivers=[d.to_dict() for d in drivers],
        matched_rules=[
            {
                "id": r.id,
                "category": r.category,
                "severity": r.severity,
                "description": r.description,
            }
            for r in unique_rules
        ],
        recommended_actions=actions,
        mitre=[r.mitre for r in unique_rules if r.mitre],
        evidence=[
            {
                "line_no": int(row.line_no),
                "ts": str(row.ts),
                "level": str(row.level),
                "component": str(row.component),
                "content": str(row.content),
            }
            for row in evidence_rows.itertuples()
        ],
        ground_truth=int(session["label"])
        if "label" in session and pd.notna(session["label"])
        else None,
    )


def _summary(
    block_id: str, alert: bool, severity: str, categories: list[str], drivers: list[Driver]
) -> str:
    if not alert:
        return f"Session {block_id} is below the alert threshold."
    what = ", ".join(categories) if categories else "anomalous behaviour"
    why = f" Strongest signal: {drivers[0].describe()}." if drivers else ""
    return f"[{severity.upper()}] {what} on {block_id}.{why}"
