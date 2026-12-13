"""Command line: python -m property_price <command>; see --help for the list."""

from __future__ import annotations

import argparse

from property_price import download, staging
from property_price.config import load_settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m property_price")
    parser.add_argument(
        "command",
        choices=[
            "download",
            "build",
            "epc",
            "match",
            "geo",
            "base",
            "backtest",
            "tune",
            "hpi-check",
            "train",
            "register",
            "monitor",
            "package",
            "report",
            "serve",
            "releases",
            "replay",
            "replay-summary",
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
    parser.add_argument("--bundle", default=None, help="model bundle (default: newest)")
    parser.add_argument("--origin", default=None, help="train: first month not used (YYYY-MM-01)")
    parser.add_argument("--trials", type=int, default=40, help="tuning trials")
    parser.add_argument("--timeout-minutes", type=int, default=150, help="tuning time limit")
    parser.add_argument(
        "--old", default=None, help="releases: earlier release folder (default: second newest)"
    )
    parser.add_argument(
        "--new", default=None, help="releases: later release folder (default: newest)"
    )
    parser.add_argument(
        "--origins", default=None, help="replay: origins, comma separated (default: headline)"
    )
    parser.add_argument(
        "--scenarios", default=None, help="replay: scenarios, comma separated (default: all)"
    )
    parser.add_argument(
        "--resume", action="store_true", help="replay: skip origins and scenarios already scored"
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    settings = load_settings()
    if args.command == "download":
        download.download(settings, force=args.force)
    if args.command == "build":
        out = staging.build(settings)
        print(out["summary"].to_string(index=False))
        print(out["exclusions"].to_string(index=False))
        print(out["checks"].to_string(index=False))
        if (out["checks"]["result"] != "pass").any():
            raise SystemExit("a data check failed")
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
    if args.command == "train":
        from datetime import date
        from pathlib import Path

        from property_price import production

        origin = date.fromisoformat(args.origin) if args.origin else None
        production.train(settings, Path(args.base) if args.base else None, origin)
    if args.command == "register":
        import json
        from pathlib import Path

        from property_price import registry

        if args.bundle:
            bundle = Path(args.bundle)
        else:
            bundle = sorted(p for p in (settings.root / "models").iterdir() if p.is_dir())[-1]
        print(json.dumps(registry.register(settings, bundle), indent=2))
    if args.command == "monitor":
        import json
        from pathlib import Path

        from property_price import monitor

        if args.bundle:
            bundle = Path(args.bundle)
        else:
            bundle = sorted(p for p in (settings.root / "models").iterdir() if p.is_dir())[-1]
        base = Path(args.base) if args.base else None
        print(json.dumps(monitor.run(settings, bundle, base), indent=2))
    if args.command == "package":
        import tarfile
        from pathlib import Path

        models = settings.root / "models"
        if args.bundle:
            bundle = Path(args.bundle)
        else:
            bundle = models / (models / "CHAMPION").read_text(encoding="utf-8").strip()
        target = models / f"{bundle.name}.tar.gz"
        with tarfile.open(target, "w:gz") as tar:
            tar.add(bundle, arcname=bundle.name)
        print(f"{target} ({target.stat().st_size} bytes)")
    if args.command == "report":
        from property_price import report

        print(f"{report.render(settings)} written from outputs/")
    if args.command == "releases":
        from pathlib import Path

        from property_price import releases

        folders = sorted(p for p in (settings.raw_dir / "releases").iterdir() if p.is_dir())
        old = Path(args.old) if args.old else folders[-2]
        new = Path(args.new) if args.new else folders[-1]
        out = releases.run(old, new, settings.outputs)
        print(out["summary"].to_string(index=False))
        print(out["fields"].to_string(index=False))
        print(out["profile"].pivot(index="age", columns="group", values="published").round(3))
    if args.command == "replay":
        from datetime import date
        from pathlib import Path

        from property_price import backtest, replay

        if args.origins:
            chosen = [date.fromisoformat(o.strip()) for o in args.origins.split(",")]
        else:
            chosen = backtest.origins(settings, "headline")
        scenarios = args.scenarios.split(",") if args.scenarios else list(replay.SCENARIOS)
        replay.run(
            settings, chosen, scenarios, Path(args.base) if args.base else None, resume=args.resume
        )
        print(replay.summarise(settings).round(2).to_string(index=False))
    if args.command == "replay-summary":
        from property_price import replay

        chosen = args.scenarios.split(",") if args.scenarios else None
        table = replay.summarise(settings, scenarios=chosen)
        show = table[table["material"] | (table["group"] == "England and Wales")]
        print(show.round(2).to_string(index=False))
    if args.command == "serve":
        import uvicorn

        uvicorn.run("property_price.service:app_factory", factory=True, host="127.0.0.1", port=8000)
