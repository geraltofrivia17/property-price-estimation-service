"""Publication-delay replay: rerun backtest origins with only the sales that had been published
by each origin.

The headline backtest uses today's Price Paid file and hides every sale dated on or after the
origin T. Land Registry publishes a sale weeks or months after it happens, so at T some earlier
sales were not yet public. This replay hides those too (from the fitting rows, the repeat-sale
pairs behind the price index and previous sales) and scores the same future sales as before.

Ages: a release published in the month before T covers sales up to two months before T, so the
latest month known at T is T - 2 months. A sale's age at T is that month minus its sale month;
the month just before T has age -1 and is never visible.

Scenarios (labels used in outputs):
- as_published: every sale before T, as in the headline backtest (a check that the replay
  reproduces it).
- first_release: sales in the month before T are hidden; everything older is visible.
- new_build_12m: first_release, and a new build is hidden until the release published 12 months
  after its sale month.
- measured: first_release, and each sale is visible with the probability measured for its age
  and group in outputs/release_profile.csv (comparison of two dated releases).
- measured_slow: as measured with every delay doubled (assumption: registration backlogs, as
  in some past years, made publication slower than in the measured releases).

Which sales are hidden is decided by a hash of the transaction id, so the same sale is hidden
from every part of the frame and the result is reproducible.
"""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from property_price import backtest, dataset, estimators, hpi, ranges
from property_price.config import Settings

SCENARIOS = ("as_published", "first_release", "new_build_12m", "measured", "measured_slow")
NEW_BUILD_MONTHS = 12
SEED = 20261212


def uniform(tid: pd.Series | np.ndarray, seed: int = SEED) -> np.ndarray:
    """A reproducible number in [0, 1) for each transaction hash."""
    x = np.asarray(tid).astype(np.uint64)
    with np.errstate(over="ignore"):
        x = (x ^ np.uint64(seed)) * np.uint64(0x9E3779B97F4A7C15)
        x ^= x >> np.uint64(31)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(29)
    return (x >> np.uint64(11)).astype(np.float64) / float(2**53)


def load_profile(path: Path) -> dict[str, np.ndarray]:
    """Published share by age, per group, from outputs/release_profile.csv."""
    table = pd.read_csv(path)
    out = {}
    for group, g in table.groupby("group"):
        g = g.sort_values("age")
        out[group] = g["published"].to_numpy(dtype=float)
    return out


def visibility(scenario: str, profile: dict[str, np.ndarray] | None = None):
    """A function (sales, origin) -> boolean array for dataset.build."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    if scenario == "as_published":
        return None
    if scenario.startswith("measured") and profile is None:
        raise ValueError("the measured scenarios need a release profile")
    slow = 2 if scenario == "measured_slow" else 1

    def rule(sales: pd.DataFrame, origin: date) -> np.ndarray:
        latest = int(hpi.month_number([origin])[0]) - 2
        age = latest - np.asarray(sales["m"])
        new_build = np.asarray(sales["old_new"].astype(str)) == "Y"
        keep = age >= 0
        if scenario == "new_build_12m":
            keep &= ~new_build | (age >= NEW_BUILD_MONTHS - 1)
        elif scenario.startswith("measured"):
            effective = np.clip(age // slow, 0, None)
            u = uniform(sales["tid"])
            for group, mask in (("existing", ~new_build), ("new_build", new_build)):
                curve = profile[group]
                at = np.minimum(effective, len(curve) - 1)
                p = np.where(effective < len(curve), curve[at], 1.0)
                keep &= ~mask | (u < p)
        return keep

    return rule


def run(
    settings: Settings,
    origins: list[date],
    scenarios: list[str],
    base_path: Path | None = None,
    profile_path: Path | None = None,
    n_jobs: int = -1,
    resume: bool = False,
) -> pd.DataFrame:
    """Score each origin under each scenario. With `resume`, origin and scenario pairs that
    already have saved predictions and results are skipped (for long runs that stop part way)."""
    b = settings.backtest
    base = str(base_path or settings.warehouse.parent / "model_base.parquet")
    profile_path = profile_path or settings.outputs / "release_profile.csv"
    profile = load_profile(profile_path) if Path(profile_path).exists() else None
    started = time.time()
    history = dataset.load_history(base)
    pairs = hpi.repeat_pairs(history)
    print(f"history {len(history):,} sales ({time.time() - started:.0f}s)", flush=True)
    out_dir = settings.outputs
    results_path = out_dir / "replay_results.csv"
    ranges_path = out_dir / "replay_ranges.csv"
    results = pd.read_csv(results_path).to_dict("records") if results_path.exists() else []
    range_rows = pd.read_csv(ranges_path).to_dict("records") if ranges_path.exists() else []
    pred_dir = settings.warehouse.parent / "replay_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for origin in origins:
        for scenario in scenarios:
            done = (pred_dir / f"{origin.isoformat()}_{scenario}.parquet").exists() and any(
                (r["origin"], r["scenario"]) == (origin.isoformat(), scenario) for r in results
            )
            if resume and done:
                print(f"{origin} {scenario}: already scored, skipped", flush=True)
                continue
            t0 = time.time()
            rule = visibility(scenario, profile)
            frame = dataset.build(
                base,
                origin,
                b.window_years,
                b.horizon_months,
                pairs if rule is None else None,
                history,
                visible=rule,
            )
            real, _ = estimators.fit_predict(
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
            key = {"origin": origin.isoformat(), "scenario": scenario}
            results = [r for r in results if (r["origin"], r["scenario"]) != tuple(key.values())]
            range_rows = [
                r for r in range_rows if (r["origin"], r["scenario"]) != tuple(key.values())
            ]
            for r in backtest.score_frame(frame.score, prices):
                results.append({**key, "fit_sales": len(frame.fit), **r})
            for r in backtest.range_frame(frame.score, prices["lightgbm"], bounds):
                range_rows.append({**key, **r})
            part = frame.score[
                [
                    "transaction_id",
                    "price",
                    "property_type",
                    "new_build",
                    "match_status",
                    "prev_real",
                    "county",
                    "region_key",
                ]
            ].copy()
            part["region_key"] = part["region_key"].astype(str)
            part["pred_lightgbm"] = prices["lightgbm"]
            for k, v in bounds.items():
                part[k] = v
            part.to_parquet(pred_dir / f"{origin.isoformat()}_{scenario}.parquet", index=False)
            pd.DataFrame(results).to_csv(results_path, index=False)
            pd.DataFrame(range_rows).to_csv(ranges_path, index=False)
            overall = {
                r["model"]: r["median_abs_pct_error"]
                for r in results
                if r["origin"] == key["origin"]
                and r["scenario"] == scenario
                and r["group"] == "England and Wales"
            }
            price = frame.score["price"].to_numpy()
            cover = 100 * np.mean((price >= rng.low) & (price <= rng.high))
            print(
                f"{origin} {scenario}: fit {len(frame.fit):,}, scored {len(frame.score):,}, "
                + ", ".join(f"{m} {v:.2f}%" for m, v in overall.items())
                + f", 80% range coverage {cover:.1f}% ({time.time() - t0:.0f}s)",
                flush=True,
            )
    return pd.DataFrame(results)


def summarise(
    settings: Settings, material_points: float = 0.2, scenarios: list[str] | None = None
) -> pd.DataFrame:
    """Pool the saved per-sale predictions by scenario over the origins every scenario has, and
    compare each scenario with as_published on the same sales. `scenarios` limits the pool
    (as_published is always included); otherwise every scenario with saved predictions counts,
    so one run at a single origin would shrink the pool to that origin.

    Writes outputs/replay_summary.csv: for each scenario and group, LightGBM median absolute %
    error and 80% range coverage, the change from as_published, and whether either change is
    at least `material_points` percentage points (error) or 1 point (coverage)."""
    from property_price import ranges as range_measures
    from property_price.metrics import price_errors

    pred_dir = settings.warehouse.parent / "replay_predictions"
    parts = {}
    for path in sorted(pred_dir.glob("*.parquet")):
        origin, scenario = path.stem.split("_", 1)
        parts.setdefault(scenario, {})[origin] = path
    if scenarios is not None:
        parts = {k: v for k, v in parts.items() if k in {*scenarios, "as_published"}}
    if "as_published" not in parts:
        raise FileNotFoundError("as_published predictions are needed to compare against")
    common = set.intersection(*(set(v) for v in parts.values()))
    rows = []
    for scenario, by_origin in parts.items():
        preds = pd.concat(
            [pd.read_parquet(by_origin[o]).assign(origin=o) for o in sorted(common)],
            ignore_index=True,
        )
        actual = preds["price"].to_numpy(dtype=float)
        for group, mask in backtest.groups(preds).items():
            if mask.sum() == 0:
                continue
            err = price_errors(actual[mask], preds["pred_lightgbm"].to_numpy()[mask])
            rng = range_measures.range_measures(
                actual[mask],
                preds["low"].to_numpy()[mask],
                preds["high"].to_numpy()[mask],
                preds["pred_lightgbm"].to_numpy()[mask],
            )
            rows.append(
                {
                    "scenario": scenario,
                    "group": group,
                    "origins": len(common),
                    "n": int(mask.sum()),
                    "median_abs_pct_error": err["median_abs_pct_error"],
                    "coverage_pct": rng["coverage_pct"],
                }
            )
    table = pd.DataFrame(rows)
    base = table[table["scenario"] == "as_published"].set_index("group")
    table["error_change"] = table["median_abs_pct_error"] - table["group"].map(
        base["median_abs_pct_error"]
    )
    table["coverage_change"] = table["coverage_pct"] - table["group"].map(base["coverage_pct"])
    table["material"] = (table["error_change"].abs() >= material_points) | (
        table["coverage_change"].abs() >= 1
    )
    table.round(3).to_csv(settings.outputs / "replay_summary.csv", index=False)
    return table
