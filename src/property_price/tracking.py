"""MLflow tracking: a local SQLite store in the repository, artefacts under mlartifacts/."""

from __future__ import annotations

import os

import pandas as pd

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402

from property_price.config import Settings

DESCRIPTIONS = {
    "b0": "Median training price by property type",
    "b1": "Median training price by outward postcode and type, falling back to district, then type",
}


def setup(settings: Settings) -> None:
    mlflow.set_tracking_uri(settings.tracking_uri)
    if mlflow.get_experiment_by_name(settings.experiment) is None:
        mlflow.create_experiment(
            settings.experiment, artifact_location=(settings.root / "mlartifacts").as_uri()
        )
    mlflow.set_experiment(settings.experiment)


def _key(text: str) -> str:
    return text.lower().replace(", ", "_").replace(" ", "_").replace("-", "_")


def log_baselines(settings: Settings, results: pd.DataFrame, train_n: int, b1_levels: dict) -> None:
    setup(settings)
    for baseline, part in results.groupby("baseline"):
        with mlflow.start_run(run_name=f"baseline-{baseline}"):
            mlflow.set_tag("model_family", "baseline")
            mlflow.set_tag("description", DESCRIPTIONS[baseline])
            mlflow.log_params(
                {
                    "train_window": "/".join(str(d) for d in settings.windows["train"]),
                    "validation_window": "/".join(str(d) for d in settings.windows["validation"]),
                    "test_window": "/".join(str(d) for d in settings.windows["test"]),
                    "train_sales": train_n,
                    "min_area_sales": settings.min_area_sales,
                }
            )
            if baseline == "b1":
                mlflow.log_params({f"b1_share_{k}": round(v, 4) for k, v in b1_levels.items()})
            for _, r in part.iterrows():
                prefix = f"{r['window']}_{_key(r['group'])}"
                for m in (
                    "median_abs_pct_error",
                    "within_10_pct",
                    "within_20_pct",
                    "mae",
                    "median_signed_pct_error",
                ):
                    mlflow.log_metric(f"{prefix}_{m}", float(r[m]))
            mlflow.log_table(part.round(2), artifact_file="baseline_results.json")


def log_model_run(settings: Settings, results: dict, meta: dict, bundle) -> None:
    setup(settings)
    res = results["model_results"]
    with mlflow.start_run(run_name="lightgbm-l1"):
        mlflow.set_tag("model_family", "lightgbm")
        mlflow.log_params(
            {
                "fitted_on": "/".join(meta["fitted_on"]),
                "fitting_sales": meta["fitting_sales"],
                "range": "/".join(str(r) for r in meta["range"]),
                "min_area_sales": meta["min_area_sales"],
            }
        )
        for _, r in res[res["model"] == "lightgbm"].iterrows():
            prefix = f"{_key(r['window'])}_{_key(r['group'])}"
            for m in ("median_abs_pct_error", "within_10_pct", "within_20_pct", "mae"):
                mlflow.log_metric(f"{prefix}_{m}", float(r[m]))
        for _, r in results["range_coverage"].iterrows():
            mlflow.log_metric(
                f"{_key(r['window'])}_{_key(r['group'])}_range_coverage_pct",
                float(r["coverage_pct"]),
            )
        for name, df in results.items():
            mlflow.log_table(df.round(2), artifact_file=f"{name}.json")
        mlflow.log_artifacts(str(bundle), artifact_path="bundle")
