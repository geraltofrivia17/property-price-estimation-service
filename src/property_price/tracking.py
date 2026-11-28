"""MLflow tracking: a local SQLite store in the repository, artefacts under mlartifacts/."""

from __future__ import annotations

import os
import re

import pandas as pd

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402

from property_price.config import Settings


def setup(settings: Settings) -> None:
    mlflow.set_tracking_uri(settings.tracking_uri)
    if mlflow.get_experiment_by_name(settings.experiment) is None:
        mlflow.create_experiment(
            settings.experiment, artifact_location=(settings.root / "mlartifacts").as_uri()
        )
    mlflow.set_experiment(settings.experiment)


def _key(text: str) -> str:
    """A metric-name-safe key: lower case, runs of other characters become one underscore."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


BACKTEST_METRICS = (
    "median_abs_pct_error",
    "within_10_pct",
    "within_20_pct",
    "median_signed_pct_error",
    "mape",
)
BACKTEST_GROUPS = (
    "England and Wales",
    "South Yorkshire",
    "type: flat",
    "new build",
    "EPC not matched",
)


def log_backtest(
    settings: Settings,
    stage: str,
    results: pd.DataFrame,
    pooled: pd.DataFrame,
    importance: pd.DataFrame,
    ranges: pd.DataFrame,
) -> None:
    """One parent run per backtest stage; one nested run per origin."""
    b = settings.backtest
    mlflow.set_tracking_uri(settings.tracking_uri)
    if mlflow.get_experiment_by_name(b.experiment) is None:
        mlflow.create_experiment(
            b.experiment, artifact_location=(settings.root / "mlartifacts").as_uri()
        )
    mlflow.set_experiment(b.experiment)
    with mlflow.start_run(run_name=f"backtest-{stage}"):
        mlflow.set_tag("stage", stage)
        mlflow.set_tag("model_settings", settings.model_source)
        mlflow.log_params(
            {
                "window_years": b.window_years,
                "horizon_months": b.horizon_months,
                "step_months": b.step_months,
                "origins": len(results["origin"].unique()),
                "min_area_sales": settings.min_area_sales,
                "ridge_max_rows": b.ridge_max_rows,
                **{f"lgbm_{k}": v for k, v in settings.model_params.items()},
            }
        )
        for _, r in pooled[pooled["group"].isin(BACKTEST_GROUPS)].iterrows():
            for m in BACKTEST_METRICS:
                mlflow.log_metric(f"{r['model']}_{_key(r['group'])}_{m}", float(r[m]))
        overall = ranges[(ranges["origin"] == "all") & ranges["group"].isin(BACKTEST_GROUPS)]
        for _, r in overall.iterrows():
            for m in ("coverage_pct", "median_width_pct"):
                mlflow.log_metric(f"range_{r['range']}_{_key(r['group'])}_{m}", float(r[m]))
        for origin, part in results.groupby("origin"):
            with mlflow.start_run(run_name=f"origin-{origin}", nested=True):
                mlflow.set_tag("origin", origin)
                mlflow.log_param("fit_sales", int(part["fit_sales"].iloc[0]))
                main = part[part["group"] == "England and Wales"]
                for _, r in main.iterrows():
                    mlflow.log_metric(f"{r['model']}_n", float(r["n"]))
                    for m in BACKTEST_METRICS:
                        mlflow.log_metric(f"{r['model']}_{m}", float(r[m]))
        mlflow.log_table(pooled.round(3), artifact_file="pooled.json")
        mlflow.log_table(results.round(3), artifact_file="results.json")
        mlflow.log_table(ranges.round(3), artifact_file="ranges.json")
        top = importance.groupby("feature")["gain"].sum().sort_values(ascending=False).reset_index()
        mlflow.log_table(top.round(1), artifact_file="importance.json")


def log_tuning(settings: Settings, summary: dict, trials: pd.DataFrame) -> None:
    b = settings.backtest
    mlflow.set_tracking_uri(settings.tracking_uri)
    if mlflow.get_experiment_by_name(b.experiment) is None:
        mlflow.create_experiment(
            b.experiment, artifact_location=(settings.root / "mlartifacts").as_uri()
        )
    mlflow.set_experiment(b.experiment)
    with mlflow.start_run(run_name="tuning-lightgbm"):
        mlflow.set_tag("stage", "tuning")
        mlflow.log_params({k: v for k, v in summary.items() if k != "best_value"})
        mlflow.log_metric("best_median_abs_pct_error", float(summary["best_value"]))
        mlflow.log_table(trials.round(4), artifact_file="trials.json")
