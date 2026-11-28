"""Rolling-origin backtests.

For each origin T (every `step_months` months), models are fitted on sales in the
`window_years` before T and score sales in the `horizon_months` from T. Nothing dated on or after
T is used to fit, including the house price index and previous sales.

Stages:
- tuning: origins used to choose model settings;
- headline: origins whose results are reported;
- final: one origin scored once, after everything else is fixed. A marker file stops it being
  scored twice.

Outputs:
- outputs/backtest_<stage>_results.csv: error measures by origin, model and group;
- outputs/backtest_<stage>_pooled.csv: error measures over all scored sales of the stage;
- outputs/backtest_<stage>_ranges.csv: 80% range coverage and width by origin and group, before
  and after conformal calibration (pooled rows have origin "all");
- outputs/backtest_<stage>_importance.csv: LightGBM gain importance by origin;
- data/warehouse/backtest_<stage>_predictions.parquet: per-sale predictions (not published).
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from property_price import dataset, estimators, hpi, ranges
from property_price.config import Settings
from property_price.metrics import price_errors

STAGES = ("tuning", "headline", "final")
TYPE_LABELS = {"D": "detached", "S": "semi-detached", "T": "terraced", "F": "flat"}
FOCUS_COUNTY = "SOUTH YORKSHIRE"


def add_months(d: date, months: int) -> date:
    k = d.year * 12 + d.month - 1 + months
    return date(k // 12, k % 12 + 1, 1)


def origins(settings: Settings, stage: str) -> list[date]:
    b = settings.backtest
    if stage == "final":
        return [b.final]
    start, end = getattr(b, stage)
    out, d = [], start
    while d <= end:
        out.append(d)
        d = add_months(d, b.step_months)
    return out


def groups(score: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean masks over scored rows for every reported group."""
    g = {"England and Wales": np.ones(len(score), dtype=bool)}
    for t, label in TYPE_LABELS.items():
        g[f"type: {label}"] = (score["property_type"] == t).to_numpy()
    g["new build"] = score["new_build"].to_numpy() == 1
    g["existing home"] = score["new_build"].to_numpy() == 0
    matched = (score["match_status"] == "matched").to_numpy()
    g["EPC matched"] = matched
    g["EPC not matched"] = ~matched
    g["previous sale known"] = score["prev_real"].notna().to_numpy()
    g["South Yorkshire"] = (score["county"] == FOCUS_COUNTY).to_numpy()
    for region in sorted(score["region_key"].astype(str).unique()):
        if region != "unknown":
            g[f"region: {region}"] = (score["region_key"].astype(str) == region).to_numpy()
    return g


def score_frame(score: pd.DataFrame, prices: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    actual = score["price"].to_numpy(dtype=float)
    for group, mask in groups(score).items():
        if mask.sum() == 0:
            continue
        for model, pred in prices.items():
            rows.append({"model": model, "group": group, **price_errors(actual[mask], pred[mask])})
    return rows


def range_frame(score: pd.DataFrame, point: np.ndarray, r: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    actual = score["price"].to_numpy(dtype=float)
    kinds = {"quantile": ("raw_low", "raw_high"), "conformal": ("low", "high")}
    for group, mask in groups(score).items():
        if mask.sum() == 0:
            continue
        for kind, (lo, hi) in kinds.items():
            m = ranges.range_measures(actual[mask], r[lo][mask], r[hi][mask], point[mask])
            rows.append({"range": kind, "group": group, **m})
    return rows


def _final_marker(settings: Settings) -> Path:
    return settings.outputs / "backtest_final_scored.json"


def run(
    settings: Settings,
    stage: str,
    base_path: Path | None = None,
    log_to_mlflow: bool = True,
    n_jobs: int = -1,
) -> pd.DataFrame:
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    if stage == "final" and _final_marker(settings).exists():
        raise RuntimeError("the final origin has already been scored; it is scored once only")
    b = settings.backtest
    base = str(base_path or settings.warehouse.parent / "model_base.parquet")
    started = time.time()
    history = dataset.load_history(base)
    pairs = hpi.repeat_pairs(history)
    print(
        f"history {len(history):,} sales, {len(pairs):,} repeat-sale pairs "
        f"({time.time() - started:.0f}s)",
        flush=True,
    )

    results, pooled_parts, importance, range_rows = [], [], [], []
    for origin in origins(settings, stage):
        t0 = time.time()
        frame = dataset.build(base, origin, b.window_years, b.horizon_months, pairs, history)
        if len(frame.score) == 0:
            print(f"{origin}: no sales to score, skipped", flush=True)
            continue
        real, gbm = estimators.fit_predict(
            frame, settings.model_params, settings.min_area_sales, b.ridge_max_rows, n_jobs
        )
        index_now = frame.score["index_now"].to_numpy()
        prices = {m: np.exp(real[m] + index_now) for m in estimators.MODELS}
        rng = ranges.fit_predict(frame, n_jobs)
        bounds = {
            "low": rng.low,
            "high": rng.high,
            "raw_low": rng.raw_low,
            "raw_high": rng.raw_high,
        }
        for r in range_frame(frame.score, prices["lightgbm"], bounds):
            range_rows.append({"origin": origin.isoformat(), **r})
        for r in score_frame(frame.score, prices):
            results.append({"origin": origin.isoformat(), "fit_sales": len(frame.fit), **r})
        keep = [
            "transaction_id",
            "price",
            "property_type",
            "new_build",
            "match_status",
            "prev_real",
            "county",
            "region_key",
            "n_all_sector",
            "n_all_outward",
        ]
        part = frame.score[keep].copy()
        part["origin"] = origin.isoformat()
        for m in estimators.MODELS:
            part[f"pred_{m}"] = prices[m]
        for k, v in bounds.items():
            part[k] = v
        pooled_parts.append(part)
        importance.append(
            pd.DataFrame(
                {
                    "origin": origin.isoformat(),
                    "feature": frame.features,
                    "gain": gbm.booster_.feature_importance("gain"),
                }
            )
        )
        overall = {
            r["model"]: r["median_abs_pct_error"]
            for r in results
            if r["origin"] == origin.isoformat() and r["group"] == "England and Wales"
        }
        price = frame.score["price"].to_numpy()
        cover = 100 * np.mean((price >= rng.low) & (price <= rng.high))
        print(
            f"{origin}: fit {len(frame.fit):,}, scored {len(frame.score):,}, median APE "
            + ", ".join(f"{m} {v:.1f}%" for m, v in overall.items())
            + f", 80% range coverage {cover:.1f}% ({time.time() - t0:.0f}s)",
            flush=True,
        )

    res = pd.DataFrame(results)
    preds = pd.concat(pooled_parts, ignore_index=True)
    preds["region_key"] = preds["region_key"].astype(str)
    pooled = pd.DataFrame(
        score_frame(preds, {m: preds[f"pred_{m}"].to_numpy() for m in estimators.MODELS})
    )
    pooled_bounds = {k: preds[k].to_numpy() for k in ("low", "high", "raw_low", "raw_high")}
    point = preds["pred_lightgbm"].to_numpy()
    range_rows += [{"origin": "all", **r} for r in range_frame(preds, point, pooled_bounds)]
    rng_table = pd.DataFrame(range_rows)
    imp = pd.concat(importance, ignore_index=True)
    settings.outputs.mkdir(parents=True, exist_ok=True)
    res.round(3).to_csv(settings.outputs / f"backtest_{stage}_results.csv", index=False)
    pooled.round(3).to_csv(settings.outputs / f"backtest_{stage}_pooled.csv", index=False)
    imp.round(1).to_csv(settings.outputs / f"backtest_{stage}_importance.csv", index=False)
    rng_table.round(3).to_csv(settings.outputs / f"backtest_{stage}_ranges.csv", index=False)
    preds.to_parquet(settings.warehouse.parent / f"backtest_{stage}_predictions.parquet")
    if stage == "final":
        _final_marker(settings).write_text(
            json.dumps({"origin": b.final.isoformat(), "scored_sales": len(preds)}, indent=2)
        )
    if log_to_mlflow:
        from property_price import tracking

        tracking.log_backtest(settings, stage, res, pooled, imp, rng_table)
    print(f"done in {time.time() - started:.0f}s", flush=True)
    return pooled
