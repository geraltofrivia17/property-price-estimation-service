"""Monitoring for a deployed bundle.

Sales registered after the bundle's origin are scored with the bundle, exactly as the service
would score them, and compared with what the backtest promised:

- performance by sale month: median absolute % error, share within 10% and 20%, bias, and 80%
  range coverage;
- drift by sale month: population stability index (PSI) of key inputs and of the prediction
  against a reference saved in the bundle (the last 12 months of fitting sales).

Status rules: "alert" when median absolute % error is more than ALERT_POINTS above the headline
backtest, when range coverage falls below ALERT_COVERAGE, or when any PSI exceeds PSI_ALERT;
"watch" when a PSI is between PSI_WATCH and PSI_ALERT; otherwise "ok". Months with fewer than
MIN_MONTH_SALES sales are reported but not judged: recent months are still being registered.

Writes outputs/monitoring/<bundle>/performance.csv, drift.csv and report.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from property_price import dataset
from property_price.config import Settings
from property_price.metrics import price_errors
from property_price.ranges import range_measures

ALERT_POINTS = 3.0
ALERT_COVERAGE = 72.0
PSI_WATCH, PSI_ALERT = 0.1, 0.25
MIN_MONTH_SALES = 2000
NUMERIC_DRIFT = ("log_floor_area", "lvl_all_sector", "imd_percentile", "prediction")
CATEGORICAL_DRIFT = ("property_type", "new_build", "leasehold", "match_status", "region_key")


def reference(rows: pd.DataFrame, prediction: np.ndarray) -> dict:
    """Bin edges and shares for the drift checks, from fitting sales."""
    ref: dict = {"numeric": {}, "categorical": {}}
    data = rows.assign(prediction=prediction)
    for col in NUMERIC_DRIFT:
        v = data[col].dropna().to_numpy(dtype=float)
        edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)[1:-1]))
        shares = _numeric_shares(data[col], edges)
        ref["numeric"][col] = {"edges": edges.tolist(), "shares": shares.tolist()}
    for col in CATEGORICAL_DRIFT:
        shares = data[col].astype(str).value_counts(normalize=True)
        ref["categorical"][col] = {str(k): float(v) for k, v in shares.items()}
    return ref


def _numeric_shares(values: pd.Series, edges) -> np.ndarray:
    """Shares per bin, with missing values as their own last bin."""
    v = values.to_numpy(dtype=float)
    missing = np.isnan(v)
    counts = np.bincount(
        np.searchsorted(edges, v[~missing], side="right"), minlength=len(edges) + 1
    )
    counts = np.append(counts, missing.sum())
    return counts / max(len(v), 1)


def psi(expected, actual, floor: float = 1e-4) -> float:
    e = np.clip(np.asarray(expected, dtype=float), floor, None)
    a = np.clip(np.asarray(actual, dtype=float), floor, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift(ref: dict, rows: pd.DataFrame, prediction: np.ndarray) -> dict[str, float]:
    data = rows.assign(prediction=prediction)
    out = {}
    for col, r in ref["numeric"].items():
        out[col] = psi(r["shares"], _numeric_shares(data[col], np.asarray(r["edges"])))
    for col, shares in ref["categorical"].items():
        now = data[col].astype(str).value_counts(normalize=True)
        keys = sorted(set(shares) | set(now.index))
        out[col] = psi([shares.get(k, 0.0) for k in keys], [now.get(k, 0.0) for k in keys])
    return out


def run(settings: Settings, bundle: Path, base_path: Path | None = None) -> dict:
    from property_price.production import Predictor  # production imports this module

    p = Predictor(bundle)
    base = str(base_path or settings.warehouse.parent / "model_base.parquet")
    origin = p.origin
    rows = dataset.load(base, origin, pd.Timestamp("2100-01-01").date())
    if rows.empty:
        raise ValueError(f"no sales on or after {origin} in the modelling table")
    history = dataset.load_history(base)
    history = history[history["sale_date"] < pd.Timestamp(origin)]
    cut = pd.Series(pd.Timestamp(origin), index=rows.index)
    rows = rows.join(dataset._previous_sale(history, rows, p.index, cut))
    feats = p.features_for(rows)
    pred = p.predict(feats)
    real_pred = np.log(pred["estimate"].to_numpy()) - p.index.value(
        feats["region_key"].astype(str), np.full(len(feats), p.index.last_month)
    )

    headline = p.meta.get("headline_backtest") or {}
    if not headline and p.meta.get("model_settings") == settings.model_source:
        # An unregistered bundle: compare with the headline backtest of the same settings.
        from property_price.registry import headline_summary

        try:
            headline = headline_summary(settings)
        except (FileNotFoundError, ValueError):
            headline = {}
    ref = p.meta.get("drift_reference")
    month = feats["sale_date"].dt.strftime("%Y-%m")
    perf_rows, drift_rows = [], []
    for label in sorted(month.unique()) + ["all"]:
        mask = (month == label).to_numpy() if label != "all" else np.ones(len(feats), bool)
        actual = feats["price"].to_numpy(dtype=float)[mask]
        e = price_errors(actual, pred["estimate"].to_numpy()[mask])
        r = range_measures(
            actual,
            pred["range_low"].to_numpy()[mask],
            pred["range_high"].to_numpy()[mask],
            pred["estimate"].to_numpy()[mask],
        )
        perf_rows.append(
            {
                "month": label,
                **e,
                "range_coverage_pct": r["coverage_pct"],
                "range_median_width_pct": r["median_width_pct"],
                "new_build_pct": float(100 * feats["new_build"].to_numpy()[mask].mean()),
            }
        )
        if ref:
            d = drift(ref, feats[mask], real_pred[mask])
            drift_rows.append({"month": label, **{f"psi_{k}": v for k, v in d.items()}})
    perf = pd.DataFrame(perf_rows)
    drift_table = pd.DataFrame(drift_rows)

    reasons, watch = [], []
    judged = perf[(perf["month"] != "all") & (perf["n"] >= MIN_MONTH_SALES)]
    if "median_abs_pct_error" in headline:
        limit = headline["median_abs_pct_error"] + ALERT_POINTS
        for _, r in judged[judged["median_abs_pct_error"] > limit].iterrows():
            reasons.append(
                f"{r['month']}: median absolute % error {r['median_abs_pct_error']:.1f}"
                f" above {limit:.1f}"
            )
    for _, r in judged[judged["range_coverage_pct"] < ALERT_COVERAGE].iterrows():
        reasons.append(f"{r['month']}: range coverage {r['range_coverage_pct']:.1f}%")
    if not drift_table.empty:
        judged_months = set(judged["month"])
        for _, r in drift_table[drift_table["month"].isin(judged_months)].iterrows():
            for col in [c for c in drift_table.columns if c.startswith("psi_")]:
                if r[col] > PSI_ALERT:
                    reasons.append(f"{r['month']}: {col} {r[col]:.2f}")
                elif r[col] > PSI_WATCH:
                    watch.append(f"{r['month']}: {col} {r[col]:.2f}")
    status = "alert" if reasons else ("watch" if watch else "ok")
    overall = perf[perf["month"] == "all"].iloc[0]
    report = {
        "bundle": p.meta["version"],
        "origin": origin.isoformat(),
        "months": int((perf["month"] != "all").sum()),
        "scored_sales": int(overall["n"]),
        "median_abs_pct_error": float(overall["median_abs_pct_error"]),
        "within_20_pct": float(overall["within_20_pct"]),
        "range_coverage_pct": float(overall["range_coverage_pct"]),
        "headline_median_abs_pct_error": headline.get("median_abs_pct_error"),
        "status": status,
        "alerts": reasons,
        "watch": watch,
    }
    out = settings.outputs / "monitoring" / p.meta["version"]
    out.mkdir(parents=True, exist_ok=True)
    perf.round(3).to_csv(out / "performance.csv", index=False)
    drift_table.round(4).to_csv(out / "drift.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
