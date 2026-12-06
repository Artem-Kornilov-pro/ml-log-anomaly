"""Markdown report: metrics plus an error analysis of what each detector misses and why.

Sessions are grouped by their *signature*: which templates of the normal write cycle are
missing and which extra templates are present. That turns "recall 0.49" into "it misses writes
that started and never finished".
"""

from __future__ import annotations

import pandas as pd

from loganomaly.workspace import Workspace

NAMES = {
    "random_forest": "RandomForest (supervised)",
    "isolation_forest": "IsolationForest (unsupervised, 3% alert budget)",
    "keyword_rule": "Keyword rule (SIEM-style baseline)",
}


def signatures(X: pd.DataFrame) -> pd.Series:
    """Template-set signature per session, as a tuple of feature names."""
    cols = [c for c in X.columns if c.startswith("T")]
    present = X[cols].to_numpy() > 0
    return pd.Series(
        [tuple(c for c, p in zip(cols, row, strict=True) if p) for row in present],
        index=X.index,
    )


def normal_cycle(X: pd.DataFrame, is_normal: pd.Series, min_share: float = 0.5) -> set[str]:
    """Templates present in at least ``min_share`` of normal sessions."""
    cols = [c for c in X.columns if c.startswith("T")]
    share = (X.loc[is_normal[is_normal].index, cols] > 0).mean()
    return set(share[share >= min_share].index)


def describe_signature(
    signature: tuple[str, ...], cycle: set[str], labels: dict[str, str], width: int = 55
) -> str:
    present = set(signature)
    missing = sorted(cycle - present, key=lambda c: int(c[1:]))
    extra = [c for c in signature if c not in cycle]
    parts = []
    if missing:
        parts.append("**missing:** " + ", ".join(f"`{labels[c][:width]}`" for c in missing))
    if extra:
        parts.append("**extra:** " + ", ".join(f"`{labels[c][:width]}`" for c in extra))
    return "<br>".join(parts) or "normal cycle, only counts differ"


def _top_signatures(
    sig: pd.Series, cycle: set[str], labels: dict[str, str], n: int = 3
) -> list[tuple[int, str]]:
    return [
        (int(cnt), describe_signature(s, cycle, labels))
        for s, cnt in sig.value_counts().head(n).items()
    ]


def build_report(ws: Workspace, top: int = 3) -> str:
    ds = ws.metrics["dataset"]
    sc = ws.scores[ws.scores["split"] == "test"]
    X = ws.features.loc[sc.index]
    sig = signatures(X)
    labels = ws.feature_labels
    anomalies = sc[sc["label"] == 1]
    train = ws.sessions["split"] == "train"
    cycle = normal_cycle(ws.features[train.to_numpy()], ws.sessions.loc[train, "label"] == 0)

    out = [
        "## Results",
        "",
        f"{ds['sessions']:,} sessions ({ds['train_sessions']:,} train / "
        f"{ds['test_sessions']:,} test, chronological split), {ds['templates']} templates. "
        f"Test anomaly rate: {ds['test_anomaly_rate']:.2%}.",
        "",
        "| Detector | Precision | Recall | F1 | PR-AUC | Alerts | False positives | Missed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in ws.metrics["models"].items():
        pr_auc = f"{m['pr_auc']:.3f}" if m["pr_auc"] is not None else "n/a"
        out.append(
            f"| {NAMES.get(name, name)} | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['f1']:.3f} | {pr_auc} | {m['alerts']:,} | {m['fp']:,} | {m['fn']:,} |"
        )

    rule_missed = anomalies[anomalies["keyword_rule_alert"] == 0]
    out += [
        "",
        "### What the keyword rule misses",
        "",
        f"The rule misses **{len(rule_missed):,} of {len(anomalies):,}** test anomalies. "
        f"RandomForest catches **{int(rule_missed['random_forest_alert'].sum()):,}** of them, "
        f"IsolationForest **{int(rule_missed['isolation_forest_alert'].sum()):,}**. "
        "Most frequent patterns among them, relative to the normal write cycle "
        f"({', '.join(f'`{labels[c][:40]}`' for c in sorted(cycle, key=lambda c: int(c[1:])))}):",
        "",
        "| Sessions | Difference from a normal session |",
        "|---:|---|",
    ]
    out += [
        f"| {n:,} | {d} |" for n, d in _top_signatures(sig[rule_missed.index], cycle, labels, top)
    ]

    for name in ("random_forest", "isolation_forest"):
        missed = anomalies[anomalies[f"{name}_alert"] == 0]
        fp = sc[(sc["label"] == 0) & (sc[f"{name}_alert"] == 1)]
        out += ["", f"### {NAMES[name]}: errors", ""]
        for title, part in (("Missed anomalies", missed), ("False positives", fp)):
            out.append(f"**{title}: {len(part):,}**")
            if len(part):
                out += ["", "| Sessions | Difference from a normal session |", "|---:|---|"]
                out += [
                    f"| {n:,} | {d} |"
                    for n, d in _top_signatures(sig[part.index], cycle, labels, top)
                ]
            out.append("")
    return "\n".join(out).rstrip() + "\n"
