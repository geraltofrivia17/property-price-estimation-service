"""Command line: python -m property_price <command>; see --help for the list."""

from __future__ import annotations

import argparse

from property_price import baselines, download, staging
from property_price.config import load_settings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m property_price")
    parser.add_argument(
        "command",
        choices=[
            "download",
            "build",
            "baselines",
            "epc",
            "match",
            "train",
            "report",
            "serve",
            "all",
        ],
    )
    parser.add_argument("--force", action="store_true", help="download again even if present")
    parser.add_argument("--no-mlflow", action="store_true", help="skip MLflow logging")
    args = parser.parse_args(argv)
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
