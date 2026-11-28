"""Simulated data in the real table layouts, for tests and for the CI image check.

`python tests/simulated.py <folder>` writes a modelling table, a postcode table and a trained
model bundle into <folder> (used by the CI workflow to build and run the service image).
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


def simulated_base(path: Path, n_props: int = 1500, seed: int = 7) -> Path:
    """A model base with the real column layout and made-up values: two regions, rising prices,
    repeat sales, and some sales without an energy certificate."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_props):
        region = "E12000003" if p % 2 else "E12000007"
        district = f"D{p % 6}"
        outward = f"S{p % 6}{p % 3}"
        sector = f"{outward} {p % 4}"
        ptype = "DSTF"[p % 4]
        level = 12 + (0.6 if region == "E12000007" else 0) + 0.2 * (p % 6) / 6 + rng.normal(0, 0.1)
        area = rng.uniform(50, 150)
        months = np.sort(rng.choice(np.arange(12, 144), size=rng.integers(1, 4), replace=False))
        for i, m in enumerate(months):
            price = np.exp(level + 0.004 * m + 0.5 * np.log(area / 90) + rng.normal(0, 0.08))
            matched = rng.random() < 0.85
            rows.append(
                {
                    "transaction_id": f"T{p}-{i}",
                    "price": int(price),
                    "sale_date": date(2010 + m // 12, m % 12 + 1, 15),
                    "property_type": ptype,
                    "old_new": "Y" if i == 0 and p % 20 == 0 else "N",
                    "duration": "L" if ptype == "F" else "F",
                    "postcode": f"{sector}A{chr(65 + p % 8)}",
                    "outward": outward,
                    "sector": sector,
                    "district": district,
                    "county": "SOUTH YORKSHIRE" if p % 6 == 0 else "OTHER",
                    "property_id": f"P{p}",
                    "match_status": "matched" if matched else "unmatched",
                    "epc_floor_area": area if matched else None,
                    "epc_rooms": int(area // 20) if matched else None,
                    "epc_age_band": "1950-1966" if matched else None,
                    "epc_built_form": "Detached" if matched else None,
                    "epc_property_type": ("Flat" if ptype == "F" else "House") if matched else None,
                    "epc_energy_rating": "C" if matched else None,
                    "epc_floor_level": "1st" if matched and ptype == "F" else None,
                    "epc_age_days": 400.0 if matched else None,
                    "easting": 400000 + 100 * (p % 50),
                    "northing": 380000 + 100 * (p % 40),
                    "lsoa": f"L{p % 30}",
                    "msoa": f"M{p % 10}",
                    "local_authority": district,
                    "region": region,
                    "country": "E92000001",
                    "rural_urban": "C1",
                    "area_class": "2a",
                    "imd_percentile": float(p % 100),
                }
            )
    out = path / "model_base.parquet"
    pd.DataFrame(rows).to_parquet(out)
    return out


def simulated_postcodes(warehouse: Path, base: Path) -> Path:
    b = pd.read_parquet(base)
    g = b.groupby("postcode").first().reset_index()
    geo = g[
        [
            "postcode",
            "lsoa",
            "msoa",
            "local_authority",
            "region",
            "country",
            "rural_urban",
            "area_class",
            "imd_percentile",
            "easting",
            "northing",
        ]
    ].copy()
    geo["lat"], geo["lon"], geo["terminated"] = 53.4, -1.5, None  # as in ONSPD: null if live
    extra = geo.iloc[[0]].assign(postcode="ZZ9 9ZZ", local_authority="D0")  # no sales
    out = warehouse / "postcodes.parquet"
    pd.concat([geo, extra]).to_parquet(out)
    return out


def main(folder: str) -> None:
    import dataclasses
    import shutil

    from property_price import production
    from property_price.config import load_settings

    root = Path(folder)
    repo = Path(__file__).resolve().parents[1]
    (root / "config").mkdir(parents=True, exist_ok=True)
    shutil.copy(repo / "config" / "settings.toml", root / "config")
    warehouse = root / "data" / "warehouse"
    warehouse.mkdir(parents=True, exist_ok=True)
    base = simulated_base(warehouse)
    simulated_postcodes(warehouse, base)
    settings = load_settings(root)
    params = dict(settings.model_params, n_estimators=50, num_leaves=15, min_child_samples=10)
    settings = dataclasses.replace(
        settings,
        model_params=params,
        backtest=dataclasses.replace(settings.backtest, window_years=4),
    )
    bundle = production.train(settings, base_path=base, n_jobs=1)
    (root / "models" / "CHAMPION").write_text(bundle.name + "\n", encoding="utf-8")
    print(bundle)


if __name__ == "__main__":
    main(sys.argv[1])
