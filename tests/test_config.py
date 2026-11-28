from datetime import date

import pytest

from property_price.config import _backtest, load_settings


def test_repository_settings_load_and_backtest_origins_are_ordered():
    s = load_settings()
    b = s.backtest
    assert b.tuning[1] < b.headline[0] <= b.headline[1] < b.final
    assert b.final == date(2026, 1, 1)
    assert s.model_params["objective"] == "regression_l1"


def _cfg(**over):
    base = {
        "window_years": 5,
        "horizon_months": 6,
        "step_months": 6,
        "tuning": ["2016-01-01", "2017-07-01"],
        "headline": ["2018-01-01", "2025-07-01"],
        "final": "2026-01-01",
        "experiment": "x",
        "ridge_max_rows": 10,
    }
    return {**base, **over}


def test_headline_origins_may_not_overlap_tuning_origins():
    with pytest.raises(ValueError, match="before headline"):
        _backtest(_cfg(headline=["2017-01-01", "2025-07-01"]))


def test_origins_must_be_month_starts():
    with pytest.raises(ValueError, match="first day"):
        _backtest(_cfg(final="2026-01-15"))
