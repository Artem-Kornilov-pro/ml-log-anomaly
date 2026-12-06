"""Command line entry point: ``loganomaly <command> [options]``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from loganomaly.config import ArtifactPaths


def _parse(args: argparse.Namespace) -> None:
    from loganomaly.pipeline import run_parse

    run_parse(
        log_path=args.log,
        out=ArtifactPaths(args.out),
        labels_path=args.labels,
        sample_frac=args.sample_frac,
        test_frac=args.test_frac,
        sim_threshold=args.sim_threshold,
    )


def _train(args: argparse.Namespace) -> None:
    from loganomaly.pipeline import run_train

    run_train(
        ArtifactPaths(args.out),
        alert_rate=args.alert_rate,
        n_estimators=args.n_estimators,
        seed=args.seed,
    )


def _demo(args: argparse.Namespace) -> None:
    """Synthetic data -> parse -> train, no downloads needed."""
    from loganomaly.data.synthetic import generate
    from loganomaly.pipeline import run_parse, run_train

    data = args.out / "data"
    generate(data / "HDFS.log", data / "anomaly_label.csv", n_blocks=args.blocks, seed=args.seed)
    paths = ArtifactPaths(args.out)
    run_parse(data / "HDFS.log", paths)
    run_train(paths, seed=args.seed)


def _report(args: argparse.Namespace) -> None:
    from loganomaly.report import build_report
    from loganomaly.workspace import Workspace

    text = build_report(Workspace.open(args.out), top=args.top)
    target = args.out / "report.md"
    target.write_text(text, encoding="utf-8")
    print(text)
    logging.info("report written to %s", target)


def _synth(args: argparse.Namespace) -> None:
    from loganomaly.data.synthetic import generate

    kinds = generate(
        args.out / "HDFS.log", args.out / "anomaly_label.csv", n_blocks=args.blocks, seed=args.seed
    )
    n_anom = sum(k != "normal" for k in kinds.values())
    logging.info("synthetic: %d blocks, %d anomalous -> %s", len(kinds), n_anom, args.out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="loganomaly", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("parse", help="parse raw HDFS logs into sessions")
    p.add_argument("--log", type=Path, required=True, help="path to HDFS.log")
    p.add_argument("--labels", type=Path, default=None, help="anomaly_label.csv (auto-detected)")
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--sample-frac", type=float, default=1.0, help="fraction of blocks to keep")
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--sim-threshold", type=float, default=0.5, help="Drain similarity threshold")
    p.set_defaults(func=_parse)

    t = sub.add_parser("train", help="build features, fit and evaluate detectors")
    t.add_argument("--out", type=Path, default=Path("artifacts"))
    t.add_argument(
        "--alert-rate",
        type=float,
        default=0.03,
        help="share of sessions the unsupervised model may alert on",
    )
    t.add_argument("--n-estimators", type=int, default=200)
    t.add_argument("--seed", type=int, default=42)
    t.set_defaults(func=_train)

    d = sub.add_parser("demo", help="run the whole pipeline on synthetic data")
    d.add_argument("--out", type=Path, default=Path("artifacts/demo"))
    d.add_argument("--blocks", type=int, default=5000)
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(func=_demo)

    r = sub.add_parser("report", help="markdown results and error analysis")
    r.add_argument("--out", type=Path, default=Path("artifacts"))
    r.add_argument("--top", type=int, default=3, help="template sets to list per error type")
    r.set_defaults(func=_report)

    s = sub.add_parser("synth", help="generate a synthetic HDFS-like dataset")
    s.add_argument("--out", type=Path, default=Path("data/synthetic"))
    s.add_argument("--blocks", type=int, default=5000)
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(func=_synth)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.func(args)


if __name__ == "__main__":
    main()
