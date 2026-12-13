"""Publication-delay replay: visibility rules and a run on the simulated model base."""

from __future__ import annotations

import dataclasses
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from simulated import simulated_base

from property_price import backtest, dataset, hpi, replay
from property_price.config import load_settings

REPO = Path(__file__).resolve().parents[1]
ORIGIN = date(2016, 1, 1)


@pytest.fixture
def project(tmp_path: Path):
    (tmp_path / "config").mkdir()
    shutil.copy(REPO / "config" / "settings.toml", tmp_path / "config")
    (tmp_path / "data" / "warehouse").mkdir(parents=True)
    settings = load_settings(tmp_path)
    b = dataclasses.replace(
        settings.backtest,
        window_years=4,
        headline=(ORIGIN, ORIGIN),
        ridge_max_rows=5000,
    )
    params = dict(settings.model_params, n_estimators=30, num_leaves=15, min_child_samples=10)
    settings = dataclasses.replace(settings, backtest=b, model_params=params)
    return settings, simulated_base(tmp_path / "data" / "warehouse")


def _sales(months_before: list[int], old_new: list[str]) -> pd.DataFrame:
    m0 = int(hpi.month_number([ORIGIN])[0])
    return pd.DataFrame(
        {
            "m": [m0 - k for k in months_before],
            "old_new": old_new,
            "tid": np.arange(len(old_new), dtype=np.uint64) * 7919 + 13,
        }
    )


def test_uniform_is_reproducible_and_spread():
    tid = np.arange(100_000, dtype=np.uint64) * 2654435761
    u = replay.uniform(tid)
    assert np.array_equal(u, replay.uniform(tid))
    assert u.min() >= 0 and u.max() < 1
    assert abs(u.mean() - 0.5) < 0.01
    assert not np.array_equal(u, replay.uniform(tid, seed=1))


def test_first_release_hides_only_the_month_before_the_origin():
    sales = _sales([1, 2, 3, 30], ["N"] * 4)
    keep = replay.visibility("first_release")(sales, ORIGIN)
    assert keep.tolist() == [False, True, True, True]
    assert replay.visibility("as_published") is None


def test_new_builds_wait_twelve_months():
    # The release before the origin is 12 months after the sale month only for sales 13 months
    # before the origin.
    sales = _sales([2, 11, 12, 13, 2], ["Y", "Y", "Y", "Y", "N"])
    keep = replay.visibility("new_build_12m")(sales, ORIGIN)
    assert keep.tolist() == [False, False, False, True, True]


def test_measured_uses_the_profile_by_age_and_group():
    profile = {"existing": np.array([0.0, 1.0]), "new_build": np.array([1.0, 0.0, 0.0])}
    sales = _sales([2, 3, 2, 3, 4, 5], ["N", "N", "Y", "Y", "Y", "Y"])
    keep = replay.visibility("measured", profile)(sales, ORIGIN)
    # Ages (months before the latest published month) are 0, 1, 0, 1, 2, 3.
    assert keep.tolist() == [False, True, True, False, False, True]
    slow = replay.visibility("measured_slow", profile)(sales, ORIGIN)
    # Doubled delays: ages 1, 2 and 3 count as 0, 1 and 1.
    assert slow.tolist() == [False, False, True, True, False, False]
    with pytest.raises(ValueError):
        replay.visibility("measured")


def test_hidden_sales_leave_fit_index_and_previous_sales_but_not_scoring(project):
    settings, base = project
    history = dataset.load_history(str(base))
    pairs = hpi.repeat_pairs(history)
    full = dataset.build(str(base), ORIGIN, 4, 6, pairs, history)
    rule = replay.visibility("first_release")
    late = dataset.build(str(base), ORIGIN, 4, 6, None, history, visible=rule)
    last_known = int(hpi.month_number([ORIGIN])[0]) - 2
    assert late.fit["m"].max() <= last_known
    assert full.fit["m"].max() == last_known + 1
    assert len(late.score) == len(full.score)
    assert set(late.score["transaction_id"]) == set(full.score["transaction_id"])
    # Previous sales seen by scored rows are never from the month before the origin.
    years = late.score["years_since_prev"].dropna()
    assert (years * 12 > 1.0).all()
    with pytest.raises(ValueError):
        dataset.build(str(base), ORIGIN, 4, 6, None, history)


def test_as_published_reproduces_the_backtest(project):
    settings, base = project
    backtest.run(settings, "headline", base, log_to_mlflow=False, n_jobs=1)
    original = pd.read_csv(settings.outputs / "backtest_headline_results.csv")
    replay.run(settings, [ORIGIN], ["as_published", "first_release"], base, n_jobs=1)
    results = pd.read_csv(settings.outputs / "replay_results.csv")
    pick = {"model": "lightgbm", "group": "England and Wales"}
    a = original[(original["model"] == pick["model"]) & (original["group"] == pick["group"])]
    r = results[(results["model"] == pick["model"]) & (results["group"] == pick["group"])]
    same = r[r["scenario"] == "as_published"]["median_abs_pct_error"].iloc[0]
    # The backtest file holds three decimals.
    assert same == pytest.approx(a["median_abs_pct_error"].iloc[0], abs=5e-4)
    assert set(r["scenario"]) == {"as_published", "first_release"}
    assert (settings.outputs / "replay_ranges.csv").exists()
    summary = replay.summarise(settings)
    ew = summary[summary["group"] == "England and Wales"].set_index("scenario")
    assert ew.loc["as_published", "error_change"] == 0
    assert ew.loc["as_published", "n"] == ew.loc["first_release", "n"]
    assert (settings.outputs / "replay_summary.csv").exists()
    only = replay.summarise(settings, scenarios=["first_release"])
    assert set(only["scenario"]) == {"as_published", "first_release"}
    # Running a scenario again replaces its rows instead of adding duplicates.
    replay.run(settings, [ORIGIN], ["first_release"], base, n_jobs=1)
    again = pd.read_csv(settings.outputs / "replay_results.csv")
    assert len(again) == len(results)
    replay.run(settings, [ORIGIN], ["first_release"], base, n_jobs=1, resume=True)
    assert len(pd.read_csv(settings.outputs / "replay_results.csv")) == len(results)
