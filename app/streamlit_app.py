"""SOC triage dashboard over loganomaly artifacts.

Run:  streamlit run app/streamlit_app.py -- --artifacts artifacts

Without artifacts (e.g. on Streamlit Community Cloud) it builds the synthetic demo on start.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Literal

try:
    import loganomaly  # noqa: F401
except ModuleNotFoundError:  # running from a checkout without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from loganomaly.config import ArtifactPaths
from loganomaly.workspace import EXPLAINABLE, Workspace

# Reference palette: categorical slots 1-2 for normal/anomalous sessions.
NORMAL, ANOMALY = "#257de0", "#f47230"
# Severity is always text + icon + color, never color alone.
BadgeColor = Literal["red", "orange", "yellow", "gray"]
SEVERITY: dict[str, tuple[BadgeColor, str, str]] = {
    "critical": ("red", ":material/crisis_alert:", "Critical"),
    "high": ("red", ":material/priority_high:", "High"),
    "medium": ("orange", ":material/warning:", "Medium"),
    "low": ("yellow", ":material/info:", "Low"),
    "info": ("gray", ":material/radio_button_unchecked:", "Info"),
}
MODEL_NAMES = {
    "random_forest": "RandomForest (supervised)",
    "isolation_forest": "IsolationForest (unsupervised)",
    "keyword_rule": "Keyword rule (SIEM-style baseline)",
}
DEMO_DIR = Path(
    os.environ.get("LOGANOMALY_DEMO_DIR", Path(tempfile.gettempdir()) / "loganomaly-demo")
)

st.set_page_config(page_title="Log anomaly triage", page_icon="🛡️", layout="wide")


def artifacts_dir() -> str | None:
    """Explicit --artifacts / env var, else a local run's output, else None (demo mode)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default=os.environ.get("LOGANOMALY_ARTIFACTS"))
    args, _ = parser.parse_known_args(sys.argv[1:])
    if args.artifacts:
        return args.artifacts
    for candidate in ("artifacts", "artifacts/demo"):
        if (Path(candidate) / "metrics.json").exists():
            return candidate
    return None


@st.cache_resource(show_spinner="Building the synthetic demo (first start only)…")
def build_demo() -> str:
    from loganomaly.pipeline import run_demo

    if not (DEMO_DIR / "metrics.json").exists():
        run_demo(ArtifactPaths(DEMO_DIR).ensure())
    return str(DEMO_DIR)


@st.cache_resource(show_spinner="Loading artifacts…")
def open_workspace(root: str) -> Workspace:
    return Workspace.open(root)


@st.cache_data(show_spinner="Explaining alerts…")
def cached_queue(root: str, model: str, split: str | None, limit: int) -> pd.DataFrame:
    return open_workspace(root).triage_queue(model, split=split, limit=limit)


def severity_badge(severity: str) -> None:
    color, icon, text = SEVERITY.get(severity, SEVERITY["info"])
    st.badge(text, icon=icon, color=color)


# --- sidebar -------------------------------------------------------------------------------
root = st.sidebar.text_input("Artifacts directory", artifacts_dir() or build_demo())
try:
    ws = open_workspace(root)
except FileNotFoundError as exc:
    st.error(
        f"{exc}. Run `loganomaly demo` or the full pipeline first (see README).",
        title="No pipeline artifacts found",
    )
    st.stop()

model = st.sidebar.segmented_control(
    "Detector",
    EXPLAINABLE,
    default=EXPLAINABLE[0],
    required=True,
    format_func=lambda m: MODEL_NAMES[m].split(" (")[0],
    help="Both are tree ensembles, so every alert comes with a TreeSHAP explanation. "
    "RandomForest is supervised; IsolationForest uses no labels.",
    key="model",
)
split_choice = st.sidebar.segmented_control(
    "Sessions",
    ["test", "all"],
    default="test",
    required=True,
    format_func=lambda s: "Test split" if s == "test" else "All",
    help="Metrics are computed on the chronological test split; train sessions were seen "
    "by the supervised model.",
    key="split",
)
split = None if split_choice == "all" else "test"
limit = st.sidebar.slider("Queue size", 20, 500, 200, step=20)
st.sidebar.caption("Ground truth is shown for evaluation only: an analyst would not have it.")

st.title(":material/shield: Log anomaly triage")
if ws.metrics["dataset"].get("synthetic"):
    st.warning(
        "These are synthetic HDFS-like logs generated so the app runs without a download. "
        "They show how the triage flow works, not how well the models perform. Results on "
        "the real HDFS_v1 dataset are in the project README.",
        title="Synthetic demo data",
        icon=":material/science:",
    )
st.caption(
    f"{MODEL_NAMES[model]} · {ws.metrics['dataset']['sessions']:,} sessions · "
    f"{ws.metrics['dataset']['templates']} log templates · artifacts: `{root}`"
)

tab_overview, tab_triage, tab_templates = st.tabs(
    ["Overview", "Triage", "Templates"], on_change="rerun", key="tab"
)

# --- overview ------------------------------------------------------------------------------
if tab_overview.open:
    with tab_overview:
        ds = ws.metrics["dataset"]
        m = ws.metrics["models"][model]
        c = st.columns(5)
        c[0].metric("Test sessions", f"{ds['test_sessions']:,}")
        c[1].metric("Anomaly rate (test)", f"{ds['test_anomaly_rate']:.2%}")
        c[2].metric("Alerts", f"{m['alerts']:,}", help="Alerts raised on the test split")
        c[3].metric("Precision", f"{m['precision']:.3f}", help="Share of alerts that are real")
        c[4].metric("Recall", f"{m['recall']:.3f}", help="Share of anomalies that raised an alert")

        st.subheader("Detector comparison (test split)")
        table = pd.DataFrame(
            [
                {
                    "detector": MODEL_NAMES[name],
                    "precision": v["precision"],
                    "recall": v["recall"],
                    "F1": v["f1"],
                    "PR-AUC": v["pr_auc"],
                    "alerts": v["alerts"],
                    "false positives": v["fp"],
                    "missed anomalies": v["fn"],
                }
                for name, v in ws.metrics["models"].items()
            ]
        )
        st.dataframe(
            table,
            alt="Precision, recall, F1 and alert volume of each detector on the test split",
            hide_index=True,
            width="stretch",
            column_config={
                k: st.column_config.NumberColumn(format="%.3f")
                for k in ("precision", "recall", "F1", "PR-AUC")
            },
        )

        st.subheader("Score distribution")
        sc = ws.scores if split is None else ws.scores[ws.scores["split"] == split]
        scores = sc[f"{model}_score"].to_numpy()
        bins = np.linspace(scores.min(), scores.max(), 41)
        rows = []
        for label, name in ((0, "Normal"), (1, "Anomalous")):
            part = scores[sc["label"].to_numpy() == label]
            if len(part) == 0:
                continue
            hist, edges = np.histogram(part, bins=bins)
            rows += [
                {"class": name, "score": (lo + hi) / 2, "share": h / len(part), "sessions": int(h)}
                for lo, hi, h in zip(edges[:-1], edges[1:], hist, strict=True)
            ]
        dist = pd.DataFrame(rows)
        color = alt.Color(
            "class:N",
            scale=alt.Scale(domain=["Normal", "Anomalous"], range=[NORMAL, ANOMALY]),
            legend=alt.Legend(title=None, orient="top"),
        )
        lines = (
            alt.Chart(dist)
            .mark_line(interpolate="step-after", strokeWidth=2)
            .encode(
                x=alt.X("score:Q", title="Anomaly score"),
                y=alt.Y("share:Q", title="Share of sessions in class", axis=alt.Axis(format="%")),
                color=color,
                tooltip=[
                    "class:N",
                    alt.Tooltip("score:Q", format=".3f"),
                    alt.Tooltip("share:Q", format=".1%"),
                    "sessions:Q",
                ],
            )
        )
        threshold = ws.detector(model).threshold
        rule = (
            alt.Chart(pd.DataFrame({"t": [threshold]}))
            .mark_rule(strokeDash=[4, 4], color="#666666")
            .encode(x="t:Q", tooltip=[alt.Tooltip("t:Q", title="alert threshold", format=".3f")])
        )
        st.altair_chart(
            (lines + rule).properties(height=280),
            width="stretch",
            alt="Anomaly score distribution of normal vs anomalous sessions, with the alert "
            "threshold",
        )
        st.caption(
            "Each class is normalised to its own size, so the rare anomalous class stays visible. "
            "Dashed line: alert threshold."
        )


def render_triage(queue: pd.DataFrame) -> None:
    f1, f2 = st.columns([2, 3], vertical_alignment="bottom")
    severities = f1.pills(
        "Severity",
        list(SEVERITY),
        selection_mode="multi",
        default=[s for s in SEVERITY if s != "info"],
        format_func=lambda s: SEVERITY[s][2],
        key="severity_filter",
    )
    categories = sorted(queue["category"].unique())
    chosen = f2.multiselect("Category", categories, default=categories, key="category_filter")
    view = queue[queue["severity"].isin(severities) & queue["category"].isin(chosen)]

    st.markdown(
        f"**{len(view)}** alerts in queue · "
        f"**{int((~view['keyword_rule']).sum())}** would be missed by the keyword rule"
    )
    display = view.assign(
        severity=view["severity"].map(lambda s: SEVERITY[s][2]),
        truth=view["label"].map({1: "anomaly", 0: "normal"}),
    ).drop(columns=["label"])
    event = st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        height=320,
        on_select="rerun",
        selection_mode="single-row",
        key="queue",
        alt="Alert queue sorted by anomaly score; select a row to open the incident",
        column_config={
            "score": st.column_config.ProgressColumn(
                "score",
                format="%.3f",
                min_value=float(queue["score"].min()) * 0.99,
                max_value=float(queue["score"].max()),
            ),
            "keyword_rule": st.column_config.CheckboxColumn(
                "rule fired", help="Would the SIEM-style keyword rule have alerted?"
            ),
            "truth": st.column_config.TextColumn("ground truth", help="Evaluation only"),
        },
    )
    if view.empty:
        st.info("No alerts match the filters.")
        return
    selected = event.selection.rows if event and event.selection else []
    block_id = view.iloc[selected[0]]["block_id"] if selected else view.iloc[0]["block_id"]

    st.divider()
    inc = ws.incident(model, block_id)
    head, export = st.columns([5, 1], vertical_alignment="center")
    with head:
        severity_badge(inc.severity)
        st.subheader(f"Incident `{inc.incident_id}`")
        st.markdown(inc.summary)
    export.download_button(
        "Export JSON",
        json.dumps(inc.to_dict(), indent=2, default=str),
        icon=":material/download:",
        file_name=f"{inc.incident_id}.json",
        mime="application/json",
        help="Incident card for a ticketing system or SOAR playbook",
    )

    k = st.columns(4)
    k[0].metric(
        "Score / threshold",
        f"{inc.score:.3f}",
        f"{inc.score - inc.threshold:+.3f}",
        delta_color="off",
    )
    k[1].metric("Events", inc.n_events)
    k[2].metric("Duration", f"{inc.duration_s:,.0f} s")
    k[3].metric("Ground truth", {1: "anomaly", 0: "normal", None: "—"}[inc.ground_truth])

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Why the model flagged it** (TreeSHAP, top drivers towards anomaly)")
        if inc.drivers:
            drv = pd.DataFrame(inc.drivers)
            drv["short"] = drv["label"].str.slice(0, 70)
            bars = (
                alt.Chart(drv)
                .mark_bar(color=NORMAL, cornerRadiusEnd=4, height=18)
                .encode(
                    x=alt.X("contribution:Q", title="Contribution to anomaly score"),
                    y=alt.Y("short:N", sort="-x", title=None, axis=alt.Axis(labelLimit=420)),
                    tooltip=[
                        alt.Tooltip("label:N", title="feature"),
                        alt.Tooltip("value:Q", title="in this session"),
                        alt.Tooltip("typical:Q", title="typical"),
                        alt.Tooltip("contribution:Q", format=".3f"),
                    ],
                )
                .properties(height=40 * len(drv) + 30)
            )
            st.altair_chart(
                bars,
                width="stretch",
                alt=f"Log templates that pushed session {block_id} towards anomaly, "
                f"strongest first: {drv['short'].iloc[0]}",
            )
            st.dataframe(
                drv[["label", "value", "typical", "direction"]].rename(
                    columns={"label": "feature", "value": "this session"}
                ),
                alt="Top drivers: count in this session vs typical normal session",
                hide_index=True,
                width="stretch",
            )
        else:
            st.write("No feature pushed this session towards anomaly.")
    with right:
        st.markdown("**Enrichment**")
        if inc.categories:
            st.markdown("Categories: " + ", ".join(f"`{c}`" for c in inc.categories))
        for r in inc.matched_rules:
            st.markdown(f"- **{r['category']}** ({r['severity']}) — {r['description']}")
        if inc.mitre:
            st.markdown(
                "MITRE ATT&CK: " + ", ".join(f"{t['technique']} {t['name']}" for t in inc.mitre)
            )
        st.markdown("**Recommended first actions**")
        for a in inc.recommended_actions or ["No playbook matched: investigate manually."]:
            st.markdown(f"- {a}")

    st.markdown("**Session log** (lines behind the decision are marked and highlighted)")
    lines = ws.session_events(block_id)[
        ["line_no", "ts", "level", "component", "content", "template_id"]
    ]
    hot = {e["line_no"] for e in inc.evidence}
    # A text marker as well as the color, so the meaning does not rely on color alone.
    lines = lines.assign(evidence=lines["line_no"].isin(hot).map({True: "◆ evidence", False: ""}))
    lines = lines[["evidence", *lines.columns.drop("evidence")]]
    styled = lines.style.apply(
        lambda row: (
            ["background-color: rgba(244,114,48,0.22)" if row["line_no"] in hot else ""] * len(row)
        ),
        axis=1,
    )
    st.dataframe(
        styled,
        alt=f"Raw log lines of session {block_id}; evidence lines are marked",
        hide_index=True,
        width="stretch",
        height=300,
    )


# --- triage --------------------------------------------------------------------------------
if tab_triage.open:
    with tab_triage:
        queue = cached_queue(root, model, split, limit)
        if queue.empty:
            st.info("No alerts for this detector and split.")
        else:
            render_triage(queue)


# --- templates -----------------------------------------------------------------------------
if tab_templates.open:
    with tab_templates:
        st.markdown(
            "How often each log template appears in normal vs anomalous sessions. "
            "Templates with high *lift* are what the rules and the models latch onto."
        )
        st.dataframe(
            ws.template_profile(),
            alt="Share of normal and anomalous sessions containing each log template",
            hide_index=True,
            width="stretch",
            height=520,
            column_config={
                "in_normal": st.column_config.NumberColumn("in normal", format="percent"),
                "in_anomalous": st.column_config.NumberColumn("in anomalous", format="percent"),
                "lift": st.column_config.NumberColumn(format="%.1f"),
            },
        )
