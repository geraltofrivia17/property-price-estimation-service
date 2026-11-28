"""80% price ranges by conformalised quantile regression (CQR), split over time.

At an origin T:
1. Two LightGBM quantile models (10th and 90th percentiles of the real log price) are fitted on
   fitting sales before T - 6 months.
2. Sales in [T - 6 months, T) calibrate them. Their real log price is taken against the index of
   the month before T - 6 months, as if those sales were being estimated from that earlier
   origin, so the calibration includes the market movement that scored sales also face.
3. The conformity score is how far each calibration sale falls outside its quantile range
   (negative when inside). The range is widened (or narrowed) by the 80% quantile of these
   scores, with the finite-sample correction, separately for each property type (a type with
   fewer than MIN_GROUP calibration sales uses the pooled value).

Romano, Patterson and Candes (2019), "Conformalized quantile regression".
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from property_price import hpi
from property_price.dataset import Frame

COVERAGE = 0.80
CALIBRATION_MONTHS = 6
MIN_GROUP = 500
QUANTILE_PARAMS = {
    "n_estimators": 600,
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}
SEED = 20261127


@dataclass
class Ranges:
    low: np.ndarray  # price
    high: np.ndarray
    raw_low: np.ndarray  # before calibration
    raw_high: np.ndarray
    adjustment: dict[str, float]  # log-scale widening by property type
    calibration_sales: int


def conformal_quantile(scores: np.ndarray, coverage: float = COVERAGE) -> float:
    """The k-th smallest conformity score, k = ceil((n + 1) * coverage); the largest score when
    k exceeds n."""
    n = len(scores)
    if n == 0:
        raise ValueError("no calibration scores")
    k = min(n, int(np.ceil((n + 1) * coverage)))
    return float(np.sort(np.asarray(scores, dtype=float))[k - 1])


def _quantile_model(alpha: float, n_jobs: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        random_state=SEED,
        n_jobs=n_jobs,
        verbose=-1,
        **QUANTILE_PARAMS,
    )


@dataclass
class RangeModel:
    low_model: lgb.LGBMRegressor
    high_model: lgb.LGBMRegressor
    adjustment: dict[str, float]  # log-scale widening by property type, and "all"
    calibration_sales: int

    def predict(self, rows: pd.DataFrame, features: list[str], index_now: np.ndarray):
        """(low, high, raw_low, raw_high) prices for `rows`."""
        pooled = self.adjustment["all"]
        widen = np.array(
            [self.adjustment.get(t, pooled) for t in rows["property_type"].astype(str)]
        )
        lo, hi = self.low_model.predict(rows[features]), self.high_model.predict(rows[features])
        hi = np.maximum(hi, lo)  # quantile models can cross
        return (
            np.exp(lo - widen + index_now),
            np.exp(hi + widen + index_now),
            np.exp(lo + index_now),
            np.exp(hi + index_now),
        )


def fit(frame: Frame, n_jobs: int = -1) -> RangeModel:
    fit_rows, features = frame.fit, frame.features
    k = frame.origin.year * 12 + frame.origin.month - 1 - CALIBRATION_MONTHS
    cal_start = pd.Timestamp(k // 12, k % 12 + 1, 1)
    proper = fit_rows[fit_rows["sale_date"] < cal_start]
    cal = fit_rows[fit_rows["sale_date"] >= cal_start]
    if len(proper) == 0 or len(cal) == 0:
        raise ValueError("not enough fitting sales to split for calibration")
    alpha = (1 - COVERAGE) / 2
    low_model = _quantile_model(alpha, n_jobs).fit(proper[features], proper["real_y"])
    high_model = _quantile_model(1 - alpha, n_jobs).fit(proper[features], proper["real_y"])

    cal_month = int(hpi.month_number([cal_start])[0]) - 1
    cal_index = frame.index.value(cal["region_key"].astype(str), np.full(len(cal), cal_month))
    y_cal = np.log(cal["price"].to_numpy(dtype=float)) - cal_index
    lo_cal, hi_cal = low_model.predict(cal[features]), high_model.predict(cal[features])
    conformity = np.maximum(lo_cal - y_cal, y_cal - hi_cal)

    pooled = conformal_quantile(conformity)
    adjustment = {"all": pooled}
    cal_type = cal["property_type"].astype(str).to_numpy()
    for t in sorted(set(cal_type)):
        part = conformity[cal_type == t]
        adjustment[t] = conformal_quantile(part) if len(part) >= MIN_GROUP else pooled
    return RangeModel(low_model, high_model, adjustment, len(cal))


def fit_predict(frame: Frame, n_jobs: int = -1) -> Ranges:
    model = fit(frame, n_jobs)
    low, high, raw_low, raw_high = model.predict(
        frame.score, frame.features, frame.score["index_now"].to_numpy()
    )
    return Ranges(low, high, raw_low, raw_high, model.adjustment, model.calibration_sales)


def range_measures(actual, low, high, point) -> dict[str, float]:
    actual, low, high, point = (np.asarray(a, dtype=float) for a in (actual, low, high, point))
    inside = (actual >= low) & (actual <= high)
    return {
        "n": int(actual.size),
        "coverage_pct": float(100 * inside.mean()),
        "below_pct": float(100 * (actual < low).mean()),
        "above_pct": float(100 * (actual > high).mean()),
        "median_width_pct": float(100 * np.median((high - low) / point)),
    }
