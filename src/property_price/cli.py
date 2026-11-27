"""Command line: python -m property_price <command>; see --help for the list."""

from __future__ import annotations

import argparse

from property_price import baselines, download, staging
from property_price.config import load_settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m property_price")
    parser.add_argument(
        "command",
        choices=[
            "download",
            "build",
            "baselines",
            "epc",
            "match",
            "geo",
            "base",
            "backtest",
            "tune",
            "hpi-check",
            "train",
            "report",
            "serve",
            "all",
        ],
    )
    parser.add_argument("--force", action="store_true", help="download again even if present")
    parser.add_argument("--no-mlflow", action="store_true", help="skip MLflow logging")
    parser.add_argument(
        "--stage",
        choices=["tuning", "headline", "final"],
        default="tuning",
        help="backtest stage (the final origin can be scored once only)",
    )
    parser.add_argument("--base", default=None, help="model base parquet (default: warehouse)")
    parser.add_argument("--trials", type=int, default=40, help="tuning trials")
    parser.add_argument("--timeout-minutes", type=int, default=150, help="tuning time limit")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    settings = load_settings()
    if args.command in ("download", "all"):
        download.download(settings, force=args.force)
    if args.command in ("build", "all"):
        out = staging.build(settings)
        print(out["summary"].to_string(index=False))
        print(out["exclusions"].to_string(index=False))
        print(out["checks"].to_string(index=False))
        if (out["checks"]["result"] != "pass").any():
            raise SystemExit("a data check failed")
    if args.command in ("baselines", "all"):
        results = baselines.run(settings, log_to_mlflow=not args.no_mlflow)
        cols = [
            "baseline",
            "window",
            "group",
            "n",
            "median_abs_pct_error",
            "within_10_pct",
            "within_20_pct",
            "mae",
        ]
        print(results[cols].round(1).to_string(index=False))
    if args.command == "epc":
        from property_price import epc

        files = epc.extract(settings)
        print(epc.stage(settings, files).to_string(index=False))
    if args.command == "match":
        from property_price import match

        out = match.run(settings)
        print(out["by_year"].to_string(index=False))
        print(out["agreement"].to_string(index=False))
    if args.command == "geo":
        from property_price import geo

        print(geo.stage(settings, geo.extract(settings)).to_string(index=False))
        print(geo.coverage(settings).to_string(index=False))
    if args.command == "base":
        from property_price import base

        print(base.build(settings).to_string(index=False))
    if args.command == "backtest":
        from pathlib import Path

        from property_price import backtest

        pooled = backtest.run(
            settings,
            args.stage,
            Path(args.base) if args.base else None,
            log_to_mlflow=not args.no_mlflow,
        )
        show = pooled[pooled["group"].isin(["England and Wales", "South Yorkshire"])]
        cols = [
            "model",
            "group",
            "n",
            "median_abs_pct_error",
            "within_10_pct",
            "within_20_pct",
            "median_signed_pct_error",
        ]
        print(show[cols].round(1).to_string(index=False))
    if args.command == "tune":
        from pathlib import Path

        from property_price import tune

        tune.run(
            settings,
            args.trials,
            args.timeout_minutes,
            Path(args.base) if args.base else None,
            log_to_mlflow=not args.no_mlflow,
        )
    if args.command == "hpi-check":
        from pathlib import Path

        from property_price import ukhpi

        base = Path(args.base) if args.base else None
        print(ukhpi.run(settings, base).round(2).to_string(index=False))
    if args.command in ("train", "all"):
        from property_price import models

        results = models.run(settings, log_to_mlflow=not args.no_mlflow)
        res = results["model_results"]
        show = res[res["group"].isin(["England and Wales", "South Yorkshire"])]
        cols = [
            "model",
            "window",
            "group",
            "n",
            "median_abs_pct_error",
            "within_10_pct",
            "within_20_pct",
            "mae",
            "median_signed_pct_error",
        ]
        print(show[cols].round(1).to_string(index=False))
        print(results["range_coverage"].round(1).to_string(index=False))
        print(results["abstention"].round(1).to_string(index=False))
    if args.command in ("report", "all"):
        from property_price import report

        report.render(settings)
        print("README.md written from outputs/")
    if args.command == "serve":
        import uvicorn

        uvicorn.run("property_price.service:app", host="127.0.0.1", port=8000)
