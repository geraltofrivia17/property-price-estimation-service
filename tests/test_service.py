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


def test_champion_marker_and_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("PROPERTY_PRICE_BUNDLE", raising=False)
    (tmp_path / "models").mkdir()
    with pytest.raises(FileNotFoundError):
        champion_bundle(tmp_path)
    (tmp_path / "models" / "CHAMPION").write_text("2026-10-x\n")
    assert champion_bundle(tmp_path) == tmp_path / "models" / "2026-10-x"
    monkeypatch.setenv("PROPERTY_PRICE_BUNDLE", "/somewhere")
    assert champion_bundle(tmp_path) == Path("/somewhere")
