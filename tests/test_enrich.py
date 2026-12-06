import json

import pandas as pd
import pytest

from loganomaly.enrich import DEFAULT_RULES, build_incident, load_rules
from loganomaly.explain import Driver

TEMPLATES = pd.DataFrame(
    {
        "template_id": [1, 2, 3],
        "template": [
            "Received block <BLK> of size <NUM> from <IP>",
            "writeBlock <BLK> received exception java.io.IOException: Connection reset by peer",
            "Got exception while serving <BLK> to <IP>:",
        ],
    }
)
SESSION = pd.Series(
    {
        "block_id": "blk_1",
        "start": pd.Timestamp("2008-11-09 20:30"),
        "end": pd.Timestamp("2008-11-09 20:31"),
        "duration_s": 60.0,
        "n_events": 3,
        "label": 1,
    }
)


def _events(template_ids: list[int]) -> pd.DataFrame:
    n = len(template_ids)
    return pd.DataFrame(
        {
            "line_no": range(n),
            "ts": [SESSION["start"]] * n,
            "level": ["INFO"] * n,
            "component": ["dfs.DataNode"] * n,
            "content": [f"line {i}" for i in range(n)],
            "template_id": template_ids,
        }
    )


@pytest.fixture(scope="module")
def rules():
    return load_rules(DEFAULT_RULES)


def test_default_rules_load(rules) -> None:
    ids = {r.id for r in rules}
    assert "hdfs-write-pipeline-failure" in ids
    assert any(r.mitre for r in rules)


def test_incident_from_rule_match(rules) -> None:
    driver = Driver("T2", TEMPLATES.template[1], value=1, typical=0, contribution=0.4)
    inc = build_incident(
        SESSION,
        _events([1, 2]),
        TEMPLATES,
        model="random_forest",
        score=0.9,
        threshold=0.5,
        drivers=[driver],
        rules=rules,
    )
    assert inc.alert and inc.severity == "high"
    assert "Data transfer failure" in inc.categories
    assert inc.recommended_actions
    assert inc.evidence[0]["content"] == "line 1"  # only the line behind the decision
    assert inc.incident_id.startswith("LA-")
    json.dumps(inc.to_dict())  # must be serialisable for a ticketing system


def test_incident_without_rule_flags_missing_events(rules) -> None:
    driver = Driver("T1", TEMPLATES.template[0], value=1, typical=3, contribution=0.3)
    inc = build_incident(
        SESSION,
        _events([1]),
        TEMPLATES,
        model="isolation_forest",
        score=0.8,
        threshold=0.5,
        drivers=[driver],
        rules=rules,
    )
    assert inc.severity == "medium"
    assert "Unusual behaviour (no known pattern)" in inc.categories
    assert "Missing expected events" in inc.categories
    assert "occurred 1x (typical 3x)" in inc.recommended_actions[-1]


def test_non_template_driver_is_not_a_missing_event(rules) -> None:
    driver = Driver(
        "duration_s", "Session duration, seconds", value=1, typical=60, contribution=0.3
    )
    inc = build_incident(
        SESSION,
        _events([1]),
        TEMPLATES,
        model="isolation_forest",
        score=0.8,
        threshold=0.5,
        drivers=[driver],
        rules=rules,
    )
    assert "Missing expected events" not in inc.categories
    assert "Session duration, seconds = 1 (typical 60)" in inc.summary


def test_below_threshold_is_info(rules) -> None:
    inc = build_incident(
        SESSION,
        _events([1]),
        TEMPLATES,
        model="random_forest",
        score=0.1,
        threshold=0.5,
        drivers=[],
        rules=rules,
    )
    assert not inc.alert and inc.severity == "info" and inc.categories == []


def test_severity_is_max_of_matched_rules(rules) -> None:
    inc = build_incident(
        SESSION,
        _events([2, 3]),
        TEMPLATES,
        model="random_forest",
        score=0.9,
        threshold=0.5,
        drivers=[],
        rules=rules,
    )
    assert inc.severity == "high"
    assert {"Data transfer failure", "Read path error"} <= set(inc.categories)
