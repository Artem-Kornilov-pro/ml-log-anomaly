"""Session feature matrix.

Every column is something an analyst can read: either the number of times a log template
occurred in the session (``T<id>``) or a plain session property. That is what makes the SHAP
explanations meaningful: "template 'Exception in receiveBlock...' occurred 2 times" instead
of "embedding dimension 127".
"""

from __future__ import annotations

import pandas as pd

SESSION_FEATURES = ("duration_s",)


def template_column(template_id: int) -> str:
    return f"T{template_id}"


def build_features(events: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """Return a frame indexed by ``block_id`` in the same order as ``sessions``."""
    counts = (
        events.groupby(["block_id", "template_id"], observed=True)
        .size()
        .unstack(fill_value=0)
        .astype("float32")
    )
    counts.columns = [template_column(int(c)) for c in counts.columns]
    counts = counts.reindex(sessions["block_id"], fill_value=0.0)
    for name in SESSION_FEATURES:
        counts[name] = sessions[name].to_numpy(dtype="float32")
    counts.index.name = "block_id"
    return counts


def feature_labels(columns: list[str], templates: pd.DataFrame) -> dict[str, str]:
    """Human-readable label for each feature column."""
    by_id = dict(zip(templates["template_id"], templates["template"], strict=True))
    labels = {}
    for col in columns:
        if col.startswith("T") and col[1:].isdigit():
            labels[col] = by_id.get(int(col[1:]), col)
        else:
            labels[col] = {"duration_s": "Session duration, seconds"}.get(col, col)
    return labels
