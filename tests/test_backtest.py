"""Backtest origins, leakage guards and an end-to-end run on a small simulated model base."""

from __future__ import annotations

import dataclasses
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from simulated import simulated_base

from property_price import backtest, dataset, estimators, hpi
from property_price.config import load_settings

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def project(tmp_path: Path):
    # Only the base settings: a tuned-settings file in the repository must not leak into tests.
    (tmp_path / "config").mkdir()
    shutil.copy(REPO / "config" / "settings.toml", tmp_path / "config")
    (tmp_path / "data" / "warehouse").mkdir(parents=True)
    settings = load_settings(tmp_path)
    b = dataclasses.replace(
        settings.backtest,
        window_years=4,
        tuning=(date(2015, 1, 1), date(2015, 1, 1)),
        headline=(date(2016, 1, 1), date(2016, 7, 1)),
        final=date(2017, 1, 1),
        ridge_max_rows=5000,
    )
    params = dict(settings.model_params, n_estimators=30, num_leaves=15, min_child_samples=10)
    settings = dataclasses.replace(settings, backtest=b, model_params=params)
    return settings, simulated_base(tmp_path / "data" / "warehouse")


def test_add_months_and_origin_schedule():
    assert backtest.add_months(date(2025, 11, 1), 3) == date(2026, 2, 1)
    settings = load_settings()
    headline = backtest.origins(settings, "headline")
    assert headline[0] == settings.backtest.headline[0]
    assert headline[-1] <= settings.backtest.headline[1]
    assert all(
        backtest.add_months(a, 6) == b for a, b in zip(headline[:-1], headline[1:], strict=True)
    )
    assert max(backtest.origins(settings, "tuning")) < min(headline)
    assert backtest.origins(settings, "final") == [settings.backtest.final]


def test_frame_uses_nothing_from_on_or_after_the_origin(project):
    settings, base = project
    history = dataset.load_history(str(base))
    pairs = hpi.repeat_pairs(history)
    origin = date(2016, 1, 1)
    frame = dataset.build(str(base), origin, 4, 6, pairs, history)
    t = pd.Timestamp(origin)
    assert frame.fit["sale_date"].max() < t
    assert frame.score["sale_date"].min() >= t
    assert frame.score["sale_date"].max() < pd.Timestamp(2016, 7, 1)
    # The index stops at the last month before the origin.
    assert frame.index.last_month == hpi.month_number([origin])[0] - 1
    # A previous sale for a scored row is always before the origin.
    years = frame.score["years_since_prev"].dropna()
    assert (years > 0).all()
    # Scored rows carry no target.
    assert "real_y" not in frame.score.columns


def test_area_median_falls_back_through_levels():
    fit = pd.DataFrame(
        {
            "outward": ["A1"] * 5 + ["A2"] * 2,
            "district": ["A"] * 7,
            "property_type": ["T"] * 7,
        }
    )
    y = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0])
    model = estimators.AreaMedian(min_sales=5).fit(fit, y)
    score = pd.DataFrame(
        {
            "outward": ["A1", "A2", "B1", "C1"],
            "district": ["A", "A", "A", "C"],
            "property_type": ["T", "T", "T", "D"],
        }
    )
    pred = model.predict(score)
    assert pred[0] == 1.0  # outward has 5 sales
    assert pred[1] == 1.0  # outward has 2 sales, so district (median of 7) is used
    assert pred[2] == 1.0  # unseen outward, district
    assert pred[3] == 1.0  # unseen type and district: overall median


def test_backtest_runs_end_to_end_and_final_is_scored_once(project):
    settings, base = project
    pooled = backtest.run(settings, "headline", base, log_to_mlflow=False, n_jobs=1)
    main = pooled[pooled["group"] == "England and Wales"].set_index("model")
    assert set(main.index) == set(estimators.MODELS)
    # On simulated data with a strong signal the tree model beats the area median.
    assert main.loc["lightgbm", "median_abs_pct_error"] < main.loc["b1", "median_abs_pct_error"]
    results = pd.read_csv(settings.outputs / "backtest_headline_results.csv")
    assert set(results["origin"]) == {"2016-01-01", "2016-07-01"}
    backtest.run(settings, "final", base, log_to_mlflow=False, n_jobs=1)
    with pytest.raises(RuntimeError, match="scored once"):
        backtest.run(settings, "final", base, log_to_mlflow=False, n_jobs=1)


def test_tuning_writes_settings_that_the_backtest_then_uses(project):
    from property_price import tune

    settings, base = project
    assert settings.model_source == "default"
    summary = tune.run(
        settings, trials=2, timeout_minutes=5, base_path=base, n_jobs=1, log_to_mlflow=True
    )
    assert summary["origin"] == "2015-01-01"  # a tuning origin, never a headline one
    reloaded = load_settings(settings.root)
    assert reloaded.model_source == "tuned"
    assert reloaded.model_params["n_estimators"] == summary["n_estimators"]
    assert reloaded.model_params["num_leaves"] == summary["num_leaves"]
    trials = pd.read_csv(settings.outputs / "tuning_trials.csv")
    assert len(trials) == 2
    with pytest.raises(ValueError, match="tuning origin"):
        tune.run(settings, 1, 1, base, origin=date(2016, 1, 1), log_to_mlflow=False)


def test_conformal_quantile_and_range_measures():
    from property_price import ranges

    scores = np.arange(1, 10, dtype=float)  # n = 9: ceil(10 * 0.8) / 9 -> 8th smallest
    assert ranges.conformal_quantile(scores, 0.8) == 8.0
    m = ranges.range_measures(
        [100, 200, 300, 400], [90, 210, 250, 100], [110, 260, 350, 300], [100, 230, 300, 200]
    )
    assert m["coverage_pct"] == 50.0
    assert m["below_pct"] == 25.0 and m["above_pct"] == 25.0


def test_backtest_writes_calibrated_ranges(project):
    settings, base = project
    assert settings.tracking_uri.startswith("sqlite:///") and str(settings.root.name) in (
        settings.tracking_uri
    )  # logs go to the temporary project, not the repository
    backtest.run(settings, "tuning", base, log_to_mlflow=True, n_jobs=1)
    assert (settings.root / "mlflow.db").exists()
    table = pd.read_csv(settings.outputs / "backtest_tuning_ranges.csv")
    pooled = table[(table["origin"] == "all") & (table["group"] == "England and Wales")]
    assert set(pooled["range"]) == {"quantile", "conformal"}
    conformal = pooled.set_index("range").loc["conformal", "coverage_pct"]
    assert 60 <= conformal <= 97  # near 80% on simulated data; small sample


def test_metric_keys_are_safe_for_mlflow():
    from property_price.tracking import _key

    assert _key("type: flat") == "type_flat"
    assert _key("region: E12000003") == "region_e12000003"
    assert _key("England and Wales, semi-detached") == "england_and_wales_semi_detached"
