import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from property_price import features as F
from property_price import models
from property_price.service import create_app, load_bundle


@pytest.fixture
def client(tmp_path):
    rng = np.random.default_rng(0)
    n = 600
    rows = pd.DataFrame(
        {
            "transaction_id": [str(i) for i in range(n)],
            "price": rng.integers(100_000, 400_000, n),
            "property_type": rng.choice(["D", "S", "T", "F"], n),
            "district": "SHEFFIELD",
            "county": "SOUTH YORKSHIRE",
            "outward": rng.choice(["S10", "S11"], n),
            "new_build": 0,
            "leasehold": 0,
            "month_of_year": rng.integers(1, 13, n),
            "fold": rng.integers(0, 5, n),
        }
    )
    rows["sector"] = rows["outward"] + " 2"
    rows["y"] = np.log(rows["price"])
    rows["sale_date"] = pd.Timestamp("2024-01-01")
    X = F.encode_out_of_fold(rows)
    small = dict(n_estimators=20, min_child_samples=5)
    point = models.lgb.LGBMRegressor(objective="regression_l1", verbose=-1, **small).fit(
        X[F.FEATURES], rows["y"]
    )
    lo, hi = (
        models.lgb.LGBMRegressor(objective="quantile", alpha=a, verbose=-1, **small).fit(
            X[F.FEATURES], rows["y"]
        )
        for a in (0.1, 0.9)
    )
    meta = {
        "model": "test",
        "fitted_on": ["2024-01-01", "2024-01-01"],
        "fitting_sales": n,
        "features": F.FEATURES,
        "range": [0.1, 0.9],
        "min_area_sales": 5,
        "created_utc": "",
        "test_median_abs_pct_error": 0,
    }
    path = models.save_bundle(
        tmp_path / "bundle", point, lo, hi, F.fit_tables(rows), models.postcode_lookup(rows), meta
    )
    load_bundle.cache_clear()
    yield TestClient(create_app(path))
    load_bundle.cache_clear()


def test_estimate_has_ordered_range(client):
    r = client.post("/estimate", json={"postcode": "s10 2ab", "property_type": "T"})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "ok"
    assert body["range_low"] <= body["estimate"] <= body["range_high"]


def test_unknown_area_is_declined(client):
    body = client.post("/estimate", json={"postcode": "EH1 1YZ", "property_type": "T"}).json()
    assert body["status"] == "declined" and body["estimate"] is None


def test_invalid_input_is_rejected(client):
    assert (
        client.post("/estimate", json={"postcode": "hello", "property_type": "T"}).status_code
        == 422
    )
    assert (
        client.post("/estimate", json={"postcode": "S10 2AB", "property_type": "O"}).status_code
        == 422
    )


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/model-info").json()["min_area_sales"] == 5
