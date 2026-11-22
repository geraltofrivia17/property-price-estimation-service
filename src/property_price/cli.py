"""Command line: python -m property_price <download | build | baselines | all>."""

from __future__ import annotations

import argparse

from property_price import baselines, download, staging
from property_price.config import load_settings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m property_price")
    parser.add_argument("command", choices=["download", "build", "baselines", "all"])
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
