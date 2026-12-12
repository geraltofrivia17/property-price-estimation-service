"""HTTP service on a bundle trained from simulated sales."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_backtest import project  # noqa: F401  (fixture)
from test_production import bundle  # noqa: F401  (fixture)

from property_price.service import champion_bundle, create_app


@pytest.fixture
def client(bundle):  # noqa: F811
    settings, base, path = bundle
    pc = pd.read_parquet(base)["postcode"].iloc[0]
    return TestClient(create_app(path)), pc


def test_estimate_ok_with_range_explanation_and_metrics(client):
    c, pc = client
    assert c.get("/health").json() == {"status": "ok"}
    r = c.post("/estimate", json={"postcode": pc, "property_type": "S", "floor_area": 95})
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert d["range_low"] <= d["estimate"] <= d["range_high"]
    assert d["estimate"] % 1000 == 0
    assert "floor area and rooms" in d["explanation"]
    assert c.get("/ready").json()["status"] == "ready"
    info = c.get("/model-info").json()
    assert info["version"] == d["model_version"]
    text = c.get("/metrics").text
    assert 'estimate_requests_total{status="ok"} 1' in text
    assert "estimate_latency_seconds_count 1" in text


def test_declines_and_validation(client):
    c, _ = client
    d = c.post("/estimate", json={"postcode": "SW1A 1AA", "property_type": "T"}).json()
    assert d["status"] == "declined" and "not found" in d["reason"]
    assert c.post("/estimate", json={"postcode": "S1 1AA", "property_type": "X"}).status_code == 422
    bad_area = {"postcode": "S1 1AA", "property_type": "T", "floor_area": 5}
    assert c.post("/estimate", json=bad_area).status_code == 422
    assert 'estimate_requests_total{status="declined"} 1' in c.get("/metrics").text


def test_invalid_numbers_and_long_inputs_are_rejected_not_errors(client):
    c, pc = client
    nan = b'{"postcode": "S1 1AA", "property_type": "T", "floor_area": NaN}'
    r = c.post("/estimate", content=nan, headers={"content-type": "application/json"})
    assert r.status_code == 422 and "input" not in r.json()["detail"][0]
    long = {"postcode": "S" * 100000, "property_type": "T"}
    assert c.post("/estimate", json=long).status_code == 422
    early = {
        "postcode": pc,
        "property_type": "T",
        "previous_price": 30000,
        "previous_sale_date": "1990-06-01",
    }
    d = c.post("/estimate", json=early).json()
    assert d["status"] == "declined" and "1995" in d["reason"]


def test_retired_postcode_is_flagged_in_the_response(bundle, tmp_path):  # noqa: F811
    import shutil

    import duckdb

    settings, base, path = bundle
    pc = pd.read_parquet(base)["postcode"].iloc[0]
    live = TestClient(create_app(path)).post(
        "/estimate", json={"postcode": pc, "property_type": "T"}
    )
    assert live.json()["postcode_terminated"] is False
    retired = shutil.copytree(path, tmp_path / path.name)
    con = duckdb.connect(str(retired / "lookup.duckdb"))
    con.execute("DROP INDEX postcodes_pk")
    con.execute("ALTER TABLE postcodes ALTER terminated TYPE VARCHAR")
    con.execute("UPDATE postcodes SET terminated = '201503' WHERE postcode = ?", [pc])
    con.close()
    c = TestClient(create_app(retired))
    d = c.post("/estimate", json={"postcode": pc, "property_type": "T"}).json()
    assert d["status"] == "ok" and d["postcode_terminated"] is True


def test_champion_marker_and_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("PROPERTY_PRICE_BUNDLE", raising=False)
    (tmp_path / "models").mkdir()
    with pytest.raises(FileNotFoundError):
        champion_bundle(tmp_path)
    (tmp_path / "models" / "CHAMPION").write_text("2026-10-x\n")
    assert champion_bundle(tmp_path) == tmp_path / "models" / "2026-10-x"
    monkeypatch.setenv("PROPERTY_PRICE_BUNDLE", "/somewhere")
    assert champion_bundle(tmp_path) == Path("/somewhere")


def test_scheduled_warm_up_loads_the_model_without_counting_an_estimate(client):
    c, _ = client
    assert 'model_info{version="not loaded"}' in c.get("/metrics").text
    # The Lambda web adapter posts the schedule's event body to /events.
    r = c.post("/events", json={"source": "warm-up"})
    assert r.status_code == 200 and r.json()["status"] == "warm"
    text = c.get("/metrics").text
    assert f'model_info{{version="{r.json()["model_version"]}"}}' in text
    assert "estimate_latency_seconds_count 0" in text
    assert c.post("/events", json={"source": "warm-up"}).status_code == 200  # already warm
