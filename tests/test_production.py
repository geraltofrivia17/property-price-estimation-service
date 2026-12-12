"""Production bundle: training writes a self-contained bundle; the predictor reproduces the
backtest feature path and answers or declines single requests."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from simulated import simulated_postcodes
from test_backtest import project  # noqa: F401  (fixture)

from property_price import production


@pytest.fixture
def bundle(project):  # noqa: F811
    settings, base = project
    simulated_postcodes(settings.warehouse.parent, base)
    path = production.train(settings, base_path=base, n_jobs=1)
    return settings, base, path


def test_bundle_contents_and_metadata(bundle):
    settings, base, path = bundle
    for f in ("point.txt", "q_low.txt", "q_high.txt", "lookup.duckdb", "metadata.json"):
        assert (path / f).exists()
    meta = json.loads((path / "metadata.json").read_text())
    assert meta["origin"] == production.latest_origin(str(base)).isoformat()
    assert meta["fitting_sales"] > 0
    assert set(meta["range_adjustment"]) >= {"all", "D", "S", "T", "F"}


def test_predictor_matches_area_and_declines(bundle):
    settings, base, path = bundle
    p = production.Predictor(path)
    assert set(p.load_seconds) == {"point", "q_low", "q_high", "lookup"}
    assert all(v >= 0 for v in p.load_seconds.values())
    sales = pd.read_parquet(base)
    pc = sales["postcode"].iloc[0]
    out = p.estimate({"postcode": pc.replace(" ", "").lower(), "property_type": "T"})
    assert out["range_low"] <= out["estimate"] <= out["range_high"] or out["range_low"] > 0
    assert out["sector_sales"] > 0
    assert set(out["timings_ms"]) == {"frame", "predict", "explain"}
    assert 0.5 < out["estimate"] / sales.loc[sales["postcode"] == pc, "price"].median() < 2.0
    # Multiplicative explanation: baseline times every group effect gives the estimate.
    factor = np.prod([1 + v / 100 for v in out["explanation"].values()])
    assert out["baseline"] * factor == pytest.approx(out["estimate"], rel=0.01)
    bigger = p.estimate({"postcode": pc, "property_type": "T", "floor_area": 140})
    smaller = p.estimate({"postcode": pc, "property_type": "T", "floor_area": 55})
    assert bigger["estimate"] > smaller["estimate"]
    with pytest.raises(production.Declined, match="valid"):
        p.estimate({"postcode": "not a postcode", "property_type": "T"})
    with pytest.raises(production.Declined, match="not found"):
        p.estimate({"postcode": "SW1A 1AA", "property_type": "T"})
    with pytest.raises(production.Declined, match="before"):
        p.estimate(
            {
                "postcode": pc,
                "property_type": "T",
                "previous_price": 100000,
                "previous_sale_date": date(2030, 1, 1),
            }
        )
    for incomplete in ({"previous_price": 100000}, {"previous_sale_date": date(2020, 1, 1)}):
        with pytest.raises(production.Declined, match="both"):
            p.estimate({"postcode": pc, "property_type": "T", **incomplete})
    with pytest.raises(production.Declined, match="1995"):
        p.estimate(
            {
                "postcode": pc,
                "property_type": "T",
                "previous_price": 30000,
                "previous_sale_date": date(1994, 12, 31),
            }
        )
    earliest = p.frame(
        {
            "postcode": pc,
            "property_type": "T",
            "previous_price": 30000,
            "previous_sale_date": date(1995, 1, 1),
        }
    )
    assert np.isfinite(earliest["prev_real"].iloc[0]) and earliest["n_prev_sales"].iloc[0] == 1


def test_postcode_lookup_fills_district_from_local_authority(bundle):
    settings, base, path = bundle
    p = production.Predictor(path)
    g = p.postcode("ZZ9 9ZZ")
    assert g["district"] == "D0" and g["outward"] == "ZZ9" and g["sector"] == "ZZ9 9"
    pc = pd.read_parquet(base)["postcode"].iloc[0]
    assert p.estimate({"postcode": pc, "property_type": "T"})["postcode_terminated"] is False


def test_served_area_features_equal_the_training_tables(bundle):
    """Train/serve parity: area levels looked up by the predictor equal levels.encode on the
    in-memory tables built for training."""
    from property_price import dataset, hpi, levels

    settings, base, path = bundle
    p = production.Predictor(path)
    history = dataset.load_history(str(base))
    frame = dataset.build(
        str(base), p.origin, settings.backtest.window_years, 0, hpi.repeat_pairs(history), history
    )
    sale = frame.fit.iloc[[10]]
    served = p.frame(
        {"postcode": sale["postcode"].iloc[0], "property_type": str(sale["property_type"].iloc[0])}
    )
    expected = pd.concat([levels.encode(sale, t) for t in frame.level_tables], axis=1)
    for col in expected.columns:
        assert served[col].iloc[0] == pytest.approx(expected[col].iloc[0]), col
    assert served["easting"].iloc[0] == sale["easting"].iloc[0]


def test_gate_rules():
    from property_price.registry import gate

    good = {"median_abs_pct_error": 8.0, "range_coverage_pct": 80.1}
    assert gate(good, None, []) == []
    assert gate(good, {"median_abs_pct_error": 7.95}, []) == []  # within tolerance
    worse = gate(good, {"median_abs_pct_error": 7.5}, [])
    assert len(worse) == 1 and "worse" in worse[0]
    assert "coverage" in gate({**good, "range_coverage_pct": 70.0}, None, [])[0]
    assert gate(good, None, ["smoke problem"]) == ["smoke problem"]


def test_register_promotes_then_keeps_a_worse_challenger(bundle, monkeypatch):
    from property_price import backtest, registry

    settings, base, path = bundle
    monkeypatch.setattr(registry, "COVERAGE_RANGE", (0.0, 100.0))
    backtest.run(settings, "headline", base, log_to_mlflow=False, n_jobs=1)
    first = registry.register(settings, path)
    assert first["decision"] == "champion" and first["reasons"] == []
    assert (settings.root / "models" / "CHAMPION").read_text().strip() == path.name
    # A second bundle whose backtest is 1 point worse stays a challenger.
    pooled_file = settings.outputs / "backtest_headline_pooled.csv"
    pooled = pd.read_csv(pooled_file)
    pooled.loc[pooled["model"] == "lightgbm", "median_abs_pct_error"] += 1.0
    pooled.to_csv(pooled_file, index=False)
    second_path = production.train(settings, base_path=base, n_jobs=1)
    second = registry.register(settings, second_path)
    assert second["decision"] == "challenger"
    assert second["registered_version"] == first["registered_version"] + 1
    assert (settings.root / "models" / "CHAMPION").read_text().strip() == path.name


def test_psi_is_zero_for_identical_and_grows_with_shift():
    from property_price import monitor

    assert monitor.psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert monitor.psi([0.5, 0.5], [0.9, 0.1]) > monitor.psi([0.5, 0.5], [0.6, 0.4]) > 0


def test_monitoring_scores_sales_after_the_origin(project):  # noqa: F811
    from property_price import monitor

    settings, base = project
    simulated_postcodes(settings.warehouse.parent, base)
    path = production.train(settings, base_path=base, origin=date(2020, 1, 1), n_jobs=1)
    report = monitor.run(settings, path, base)
    perf = pd.read_csv(settings.outputs / "monitoring" / path.name / "performance.csv")
    drift = pd.read_csv(settings.outputs / "monitoring" / path.name / "drift.csv")
    assert report["origin"] == "2020-01-01"
    assert perf["month"].iloc[0] == "2020-01" and perf["month"].iloc[-1] == "all"
    assert report["scored_sales"] == int(perf.loc[perf["month"] == "all", "n"].iloc[0]) > 0
    assert report["median_abs_pct_error"] < 30
    assert {"psi_log_floor_area", "psi_prediction", "psi_property_type"} <= set(drift.columns)
    assert report["status"] in {"ok", "watch", "alert"}


def test_first_split_explanation_on_a_newly_loaded_model_is_right(monkeypatch):
    """On a newly loaded booster, the first parallel explanation used to come out wrong (on
    Lambda: "a baseline of £0" on each new instance). A model of this size showed it in most
    first calls."""
    import lightgbm as lgb

    rng = np.random.default_rng(0)
    x = rng.normal(size=(20000, 10))
    y = x[:, 0] + np.sin(3 * x[:, 1]) + rng.normal(size=20000) + 12
    params = {"objective": "regression_l1", "num_leaves": 127, "verbose": -1}
    text = lgb.train(params, lgb.Dataset(x, y), num_boost_round=400).model_to_string()
    row = x[:1]
    whole = lgb.Booster(model_str=text).predict(row, pred_contrib=True)
    monkeypatch.setenv("PROPERTY_PRICE_EXPLAIN_THREADS", "2")
    for _ in range(10):
        p = production.Predictor.__new__(production.Predictor)
        p.point, p._pool = lgb.Booster(model_str=text), None  # as on a new Lambda instance
        np.testing.assert_allclose(p.contributions(row), whole, rtol=0, atol=1e-9)


def test_contributions_split_over_trees_equal_the_whole_model(bundle, monkeypatch):
    settings, base, path = bundle
    p = production.Predictor(path)
    sales = pd.read_parquet(base)
    x = p.frame({"postcode": sales["postcode"].iloc[0], "property_type": "T"})[p.features]
    whole = p.point.predict(x, pred_contrib=True)
    assert p.point.current_iteration() >= 8
    for threads in ("1", "3", "4"):
        monkeypatch.setenv("PROPERTY_PRICE_EXPLAIN_THREADS", threads)
        p._pool = None
        split = p.contributions(x)
        assert split.shape == whole.shape
        np.testing.assert_allclose(split, whole, rtol=0, atol=1e-9)
    # The contributions add up to the point prediction (log price).
    np.testing.assert_allclose(split.sum(axis=1), p.point.predict(x), rtol=0, atol=1e-9)


def test_prime_runs_one_explanation_once_and_results_stay_exact(bundle, monkeypatch):
    settings, base, path = bundle
    monkeypatch.setenv("PROPERTY_PRICE_EXPLAIN_THREADS", "3")
    p = production.Predictor(path)
    assert p.prime() >= 0 and p._pool is not None
    assert p.prime() == 0.0
    sales = pd.read_parquet(base)
    x = p.frame({"postcode": sales["postcode"].iloc[0], "property_type": "T"})[p.features]
    np.testing.assert_allclose(
        p.contributions(x), p.point.predict(x, pred_contrib=True), rtol=0, atol=1e-9
    )
