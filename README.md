# ml-log-anomaly

[![CI](https://github.com/Artem-Kornilov-pro/ml-log-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/Artem-Kornilov-pro/ml-log-anomaly/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Interpretable log anomaly detection for SOC triage.** The pipeline parses raw logs into
sessions, scores them with tree ensembles and explains every alert in terms an analyst can
act on. The output is not *"session 4812 has score 0.87"* but an incident card. A real one
from HDFS_v1, for an anomaly that a keyword rule cannot see because no error was ever logged:

> **● MEDIUM — Unusual behaviour (no known pattern), Missing expected events**
> on `blk_-3421045249000458587`
> - `'Received block <BLK> of size <NUM> from <IP>'` occurred **0x** (typical 3x)
> - `'BLOCK* NameSystem.addStoredBlock: blockMap updated …'` occurred **0x** (typical 3x)
> - `'Receiving block <BLK> src: <IP> dest: <IP>'` occurred **1x** (typical 3x)
>
> *The write started and never completed.* [Export JSON → ticket / SOAR]

## Why

A SOC drowns in alerts. A detector that only outputs a score moves the problem without
solving it: the analyst still has to open the raw logs and work out *what* happened. This
project covers the first-response loop:

1. **Detect.** Find unusual sessions, with or without labels.
2. **Explain.** Show which log events drove the decision and how they differ from normal.
3. **Enrich.** Attach category, severity, recommended first actions and MITRE ATT&CK
   (for security sources) as a JSON incident card.
4. **Compare with the baseline.** Every alert shows whether a plain SIEM keyword rule
   would have caught it.

## How it works

```mermaid
flowchart LR
    A[Raw logs] --> B[Header parsing<br/>+ block id extraction]
    B --> C[Drain3 templates<br/>masking + cache]
    C --> D[Sessions<br/>per HDFS block]
    D --> E[Features<br/>template counts]
    E --> F1[IsolationForest<br/>unsupervised]
    E --> F2[RandomForest<br/>supervised]
    E --> F3[Keyword rule<br/>SIEM baseline]
    F1 & F2 --> G[TreeSHAP<br/>drivers vs typical]
    G --> H[Enrichment rules<br/>severity, actions, ATT&CK]
    H --> I[Incident card<br/>+ Streamlit triage UI]
```

| Stage | Module | Key decision |
|---|---|---|
| Parsing | [`parsing.py`](src/loganomaly/parsing.py) | Block ids, IPs, paths and numbers are masked *before* Drain3. Masked lines are cached, which makes parsing 11M lines feasible on a laptop. |
| Sessions | [`sessions.py`](src/loganomaly/sessions.py) | **Chronological** train/test split: the model never sees sessions from the future. Sampling is by block hash, so sessions are never cut in half. |
| Features | [`features.py`](src/loganomaly/features.py) | One feature per log template. SHAP on sentence embeddings would explain *"dimension 127"*; on template counts it explains *"this log line occurred 3 times"*. |
| Models | [`models.py`](src/loganomaly/models.py) | IsolationForest threshold = **alert budget** (the share of sessions the SOC can triage), not an assumed contamination. RandomForest threshold is tuned on the latest training window. |
| Explanations | [`explain.py`](src/loganomaly/explain.py) | Signs are normalised (positive = towards anomaly) for both models. Each driver is shown next to its typical value, so *missing* events are visible too. |
| Enrichment | [`enrichment_rules.yaml`](src/loganomaly/resources/enrichment_rules.yaml) | Rules are data, not code. Alerts matching no rule are surfaced as *unusual behaviour*: the cases where ML adds value beyond the rules. |
| UI | [`app/streamlit_app.py`](app/streamlit_app.py) | Triage queue → incident card → highlighted raw logs → JSON export. |

## Quick start (no download, about 10 seconds)

```bash
uv sync --all-extras
uv run loganomaly demo                       # synthetic HDFS-like data -> parse -> train
uv run streamlit run app/streamlit_app.py -- --artifacts artifacts/demo
```

Or with Docker:

```bash
docker build -t loganomaly . && docker run --rm -p 8501:8501 loganomaly   # http://localhost:8501
```

### Deploy to Streamlit Community Cloud

At [share.streamlit.io](https://share.streamlit.io) choose this repository, branch `main`,
main file `app/streamlit_app.py`, and Python 3.12 under *Advanced settings*. Dependencies
come from [`app/requirements.txt`](app/requirements.txt). Without pipeline artifacts the app
builds the synthetic demo on first start (a few seconds) and labels it as synthetic.

The synthetic generator uses real HDFS message templates and five anomaly kinds, including
a *silent* one (a replica never completes, no error is logged). It only checks that the
pipeline works end to end. Its numbers say nothing about real-world quality.

## Real data: Loghub HDFS_v1

11.2M log lines from a 203-node Hadoop cluster, 575k block sessions, about 2.9% labelled
anomalous by Hadoop experts ([Loghub](https://github.com/logpai/loghub)).

```bash
cd data/raw
curl -L -o HDFS_v1.zip "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1"
unzip HDFS_v1.zip -d HDFS_v1 && cd ../..

make hdfs SAMPLE_FRAC=0.1    # 10% of blocks: ~25s; drop SAMPLE_FRAC for the full run
make dashboard
uv run loganomaly report     # results + error analysis as markdown
```

The full run on a 16 GB Apple-silicon laptop takes about 55s to parse all 11.2M lines
(peak memory 2.7 GB) and about 10s to train and score all three detectors.

## Results on HDFS_v1

Full dataset, chronological split: 460,049 train and 115,012 test sessions (test anomaly
rate 1.46%), 46 mined templates.

| Detector | Precision | Recall | F1 | PR-AUC | Alerts | Missed |
|---|---:|---:|---:|---:|---:|---:|
| RandomForest (supervised) | 1.000 | 0.996 | **0.998** | 1.000 | 1,672 | 7 |
| Keyword rule (SIEM-style baseline) | 1.000 | 0.490 | 0.658 | n/a | 823 | 856 |
| IsolationForest (unsupervised, 3% alert budget) | 0.328 | 0.710 | 0.449 | 0.701 | 3,631 | 487 |
| Keyword rule **OR** IsolationForest | 0.361 | 0.819 | 0.501 | n/a | 3,814 | 304 |

Full error analysis: [`docs/results_hdfs.md`](docs/results_hdfs.md).

**What the numbers say**

- **A keyword rule is precise but blind to silent failures.** It never fires on a normal
  session, but it misses half of the anomalies. Of those 856, **463 are writes that started
  and never finished**: `allocateBlock` and `Receiving block` are there, then nothing. No
  error is ever logged, so no keyword can match. RandomForest catches 849 of the 856, and
  the incident card explains them as *missing expected events*
  (`'Received block …' occurred 0x (typical 3x)`).
- **For an unsupervised model, "frequent" means "normal".** IsolationForest misses 177
  sessions with an explicit `Unexpected error trying to delete block`. A burst of these
  errors in the training period hit 1.1% of sessions, so the model learned them as normal
  behaviour. Failure storms in the training window poison unsupervised baselines. That is
  why the rule and the model complement each other: their union reaches 0.82 recall.
- **"Rare" does not mean "malicious".** 1,951 of IsolationForest's 2,439 false positives
  are normal sessions with an extra `Verification succeeded` (a periodic block scanner
  check). The SHAP drivers make this visible in one click, and a suppression rule would
  remove most of this noise.
- **Supervised results on HDFS are near-perfect**, in line with published results for
  this benchmark. HDFS anomalies are highly regular, and a SOC rarely has labels like
  these. The realistic path is to start with rules plus an unsupervised model, then
  collect analyst verdicts from the triage UI as labels.

## CLI

```text
loganomaly parse  --log HDFS.log [--labels anomaly_label.csv] [--sample-frac 0.1] [--out artifacts]
loganomaly train  [--out artifacts] [--alert-rate 0.03] [--n-estimators 200]
loganomaly demo   [--out artifacts/demo]
loganomaly synth  [--out data/synthetic] [--blocks 5000]
```

Artifacts: `events.parquet`, `sessions.parquet`, `templates.csv`, `features.parquet`,
`scores.parquet`, `metrics.json`, `models/*.joblib`.

## Limitations

- **HDFS failures are not attacks.** HDFS_v1 is a standard, well-labelled benchmark for log
  anomaly detection, but its anomalies are operational failures. The enrichment rules
  already contain ATT&CK-mapped examples for auth logs; a security dataset is on the
  [roadmap](https://github.com/Artem-Kornilov-pro/ml-log-anomaly/issues/7).
- **Drain3 sees the test period.** Template mining is unsupervised and runs over all logs,
  as in most of the literature. In production it would run online.
- **Bag of templates ignores order.** "Error then recovery" and "recovery then error" look
  the same. Sequence models (DeepLog, LogBERT) capture order but are much harder to explain.
- **Drain merges near-identical lines.** For example, `PacketResponder … terminating` and
  `… Interrupted.` share a template. `--sim-threshold` trades this off against template
  explosion.
- **Unsupervised ≠ label-free magic.** IsolationForest learns whatever was frequent in the
  training window, including failure storms (see results). Retraining windows and
  suppression of known-benign patterns matter as much as the algorithm.
- **The supervised model needs labels**, which a real SOC rarely has. IsolationForest with
  an alert budget is the realistic starting point. Analyst verdicts from the triage UI
  could feed the supervised model later.

## Development

```bash
make install   # uv sync --all-extras
make lint      # ruff
make test      # pytest + coverage, incl. Streamlit AppTest
```

## Roadmap

- [#6](https://github.com/Artem-Kornilov-pro/ml-log-anomaly/issues/6) Compare template
  counts with sentence-transformer embeddings.
- [#7](https://github.com/Artem-Kornilov-pro/ml-log-anomaly/issues/7) Security dataset
  (AIT-LDS / OTRF Security-Datasets) with ATT&CK-mapped enrichment.

## References

- He et al., *Drain: An Online Log Parsing Approach with Fixed Depth Tree*, ICWS 2017.
- Xu et al., *Detecting Large-Scale System Problems by Mining Console Logs*, SOSP 2009 (HDFS dataset).
- Zhu et al., *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics*, ISSRE 2023.
- Lundberg et al., *From local explanations to global understanding with explainable AI for trees*, Nature MI 2020 (TreeSHAP).

## License

MIT
