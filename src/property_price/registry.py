"""Model registry with a promotion gate.

A bundle from `production.train` is registered in MLflow as a new version of
"property-price-estimator". The backtest validates the training procedure, so the version carries
the headline backtest results of the settings it was trained with. It becomes the champion only if
every check passes:

1. the headline backtest exists for the same model settings as the bundle;
2. median absolute % error (England and Wales) is no worse than the current champion's by more
   than TOLERANCE_POINTS;
3. 80% range coverage in the headline backtest is between 77% and 83%;
4. a smoke test: the bundle loads and gives a positive estimate, with a range around it, for
   sample postcodes from every region.

Otherwise the version is tagged "challenger". The champion's folder name is written to
models/CHAMPION, which the service reads.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from property_price.config import Settings
from property_price.production import Declined, Predictor

MODEL_NAME = "property-price-estimator"
TOLERANCE_POINTS = 0.1
COVERAGE_RANGE = (77.0, 83.0)


def headline_summary(settings: Settings) -> dict:
    pooled = pd.read_csv(settings.outputs / "backtest_headline_pooled.csv")
    ranges = pd.read_csv(settings.outputs / "backtest_headline_ranges.csv")
    results = pd.read_csv(settings.outputs / "backtest_headline_results.csv")
    main = pooled[(pooled["model"] == "lightgbm") & (pooled["group"] == "England and Wales")]
    b1 = pooled[(pooled["model"] == "b1") & (pooled["group"] == "England and Wales")]
    cover = ranges[
        (ranges["origin"] == "all")
        & (ranges["range"] == "conformal")
        & (ranges["group"] == "England and Wales")
    ]
    if main.empty or cover.empty:
        raise ValueError("headline backtest outputs are incomplete")
    m, c = main.iloc[0], cover.iloc[0]
    return {
        "origins": int(results["origin"].nunique()),
        "scored_sales": int(m["n"]),
        "median_abs_pct_error": float(m["median_abs_pct_error"]),
        "within_10_pct": float(m["within_10_pct"]),
        "within_20_pct": float(m["within_20_pct"]),
        "b1_median_abs_pct_error": float(b1.iloc[0]["median_abs_pct_error"]),
        "range_coverage_pct": float(c["coverage_pct"]),
        "range_median_width_pct": float(c["median_width_pct"]),
    }


def smoke_test(bundle: Path) -> list[str]:
    """Problems found when estimating one known postcode per region (empty list = passed)."""
    p = Predictor(bundle)
    sample = p.con.execute("""
        SELECT region, min(postcode) AS postcode FROM postcodes
        WHERE NOT coalesce(terminated, false) AND district IS NOT NULL
        GROUP BY region ORDER BY region""").df()
    problems = []
    for pc in sample["postcode"]:
        for ptype in ("D", "S", "T", "F"):
            try:
                out = p.estimate({"postcode": pc, "property_type": ptype})
            except Declined:
                continue
            if not (out["estimate"] > 0 and out["range_low"] < out["range_high"]):
                problems.append(
                    f"{pc} {ptype}: estimate {out['estimate']:.0f}, range "
                    f"{out['range_low']:.0f}-{out['range_high']:.0f}"
                )
    if len(sample) == 0:
        problems.append("no postcodes in the bundle")
    return problems


def gate(candidate: dict, champion: dict | None, problems: list[str]) -> list[str]:
    """Reasons the candidate may not be promoted (empty list = promote)."""
    reasons = list(problems)
    lo, hi = COVERAGE_RANGE
    if not lo <= candidate["range_coverage_pct"] <= hi:
        reasons.append(
            f"range coverage {candidate['range_coverage_pct']:.1f}% outside {lo:.0f}-{hi:.0f}%"
        )
    if champion is not None:
        limit = champion["median_abs_pct_error"] + TOLERANCE_POINTS
        if candidate["median_abs_pct_error"] > limit:
            reasons.append(
                f"median absolute % error {candidate['median_abs_pct_error']:.2f} "
                f"is worse than the champion's {champion['median_abs_pct_error']:.2f}"
            )
    return reasons


def register(settings: Settings, bundle: Path) -> dict:
    import mlflow
    from mlflow import MlflowClient

    from property_price import tracking

    meta_path = bundle / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    settings_file = settings.root / "config" / "model_tuned.toml"
    if not (settings.outputs / "backtest_headline_results.csv").exists():
        raise FileNotFoundError("run the headline backtest before registering a model")
    summary = headline_summary(settings)
    if meta["model_settings"] != settings.model_source:
        raise ValueError("the bundle and the current settings use different model settings")
    meta["headline_backtest"] = summary
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    tracking.setup(settings)
    client = MlflowClient(settings.tracking_uri)
    champion = None
    try:
        current = client.get_model_version_by_alias(MODEL_NAME, "champion")
        champion = json.loads(client.get_run(current.run_id).data.params["headline_backtest"])
    except Exception:  # no registered model or no champion yet
        current = None

    problems = smoke_test(bundle)
    reasons = gate(summary, champion, problems)
    with mlflow.start_run(run_name=f"bundle-{meta['version']}") as run:
        mlflow.set_tag("model_settings", meta["model_settings"])
        mlflow.log_params(
            {
                "bundle_version": meta["version"],
                "origin": meta["origin"],
                "fitting_sales": meta["fitting_sales"],
                "headline_backtest": json.dumps(summary),
                "tuned_settings_file": settings_file.name if settings_file.exists() else "none",
            }
        )
        mlflow.log_metrics({f"headline_{k}": v for k, v in summary.items()})
        mlflow.log_artifacts(str(bundle), artifact_path="bundle")
    if not client.search_registered_models(filter_string=f"name = '{MODEL_NAME}'"):
        client.create_registered_model(MODEL_NAME, description=__doc__.split("\n\n")[0])
    version = client.create_model_version(
        MODEL_NAME, source=f"{run.info.artifact_uri}/bundle", run_id=run.info.run_id
    )
    client.set_model_version_tag(MODEL_NAME, version.version, "bundle", meta["version"])
    decision = "champion" if not reasons else "challenger"
    client.set_registered_model_alias(MODEL_NAME, decision, version.version)
    if decision == "champion":
        (settings.root / "models" / "CHAMPION").write_text(bundle.name + "\n", encoding="utf-8")
    report = {
        "bundle": meta["version"],
        "registered_version": int(version.version),
        "decision": decision,
        "reasons": reasons,
        "candidate": summary,
        "previous_champion": champion,
        "previous_champion_version": int(current.version) if current else None,
    }
    settings.outputs.mkdir(parents=True, exist_ok=True)
    (settings.outputs / "promotion.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
