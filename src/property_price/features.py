"""Features from location, property type, tenure and date, built without leaking the target.

Area price levels are the mean log price of sales in the fitting window at four levels:
property type; district and type; outward postcode and type; postcode sector and type
(sector = outward code plus the first character of the inward code, e.g. "S10 1").
Each level is shrunk towards the level above it, so small areas lean on their wider area.

For rows used to fit a model, each row's own sale is kept out of its area level by using
out-of-fold sums (5 folds by transaction id). Rows being scored, and requests to the service,
use the full fitting-window tables through the same `encode` function.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

SHRINK = 5.0  # weight of the wider area, in sales
FOLDS = 5
LEVELS = {
    "type": ["property_type"],
    "district": ["district", "property_type"],
    "outward": ["outward", "property_type"],
    "sector": ["sector", "property_type"],
    "outward_all": ["outward"],
}
CATEGORICAL = ["property_type", "county"]
FEATURES = [
    "property_type",
    "county",
    "new_build",
    "leasehold",
    "month_of_year",
    "enc_type",
    "enc_district",
    "enc_outward",
    "enc_sector",
    "enc_outward_all",
    "log_n_district",
    "log_n_outward",
    "log_n_sector",
]


@dataclass
class AreaTables:
    """Sum and count of log price per area, from one fitting window."""

    tables: dict[str, pd.DataFrame]
    global_mean: float
    counties: list[str]


SALE_COLUMNS = """transaction_id, price, ln(price) AS y, sale_date, property_type, county,
    district, outward, outward || ' ' || substr(split_part(postcode, ' ', 2), 1, 1) AS sector,
    CASE WHEN old_new = 'Y' THEN 1 ELSE 0 END AS new_build,
    CASE WHEN duration = 'L' THEN 1 ELSE 0 END AS leasehold,
    month(sale_date) AS month_of_year,
    abs(hash(transaction_id)) % 5 AS fold"""


def load_rows(con: duckdb.DuckDBPyConnection, start, end) -> pd.DataFrame:
    return con.execute(
        f"SELECT {SALE_COLUMNS} FROM sales WHERE sale_date BETWEEN ? AND ?", [start, end]
    ).df()


def fit_tables(rows: pd.DataFrame) -> AreaTables:
    tables = {
        name: rows.groupby(keys, as_index=False)
        .agg(s=("y", "sum"), n=("y", "size"))
        .astype({"n": "int64"})
        for name, keys in LEVELS.items()
    }
    counties = sorted(rows["county"].dropna().unique().tolist())
    return AreaTables(tables=tables, global_mean=float(rows["y"].mean()), counties=counties)


def _shrink(s, n, prior):
    return (s + SHRINK * prior) / (n + SHRINK)


def _combine(df: pd.DataFrame, sums: dict[str, tuple[np.ndarray, np.ndarray]], g: float):
    s, n = sums["type"]
    df["enc_type"] = _shrink(s, n, g)
    for level, parent in (
        ("district", "enc_type"),
        ("outward", "enc_district"),
        ("sector", "enc_outward"),
    ):
        s, n = sums[level]
        df[f"enc_{level}"] = _shrink(s, n, df[parent].to_numpy())
        df[f"log_n_{level}"] = np.log1p(n)
    s, n = sums["outward_all"]
    df["enc_outward_all"] = _shrink(s, n, g)
    df["n_outward"] = sums["outward"][1]
    return df


def encode(rows: pd.DataFrame, area: AreaTables) -> pd.DataFrame:
    """Features for rows scored against a fitted window (also used by the service)."""
    df = rows.copy()
    sums = {}
    for name, keys in LEVELS.items():
        merged = df[keys].merge(area.tables[name], on=keys, how="left")
        sums[name] = (merged["s"].fillna(0).to_numpy(), merged["n"].fillna(0).to_numpy())
    return _finish(_combine(df, sums, area.global_mean), area)


def encode_out_of_fold(rows: pd.DataFrame) -> pd.DataFrame:
    """Features for the fitting rows: each row's own fold is removed from every area sum."""
    df = rows.copy()
    sums = {}
    g = float(df["y"].mean())
    for name, keys in LEVELS.items():
        total = df.groupby(keys)["y"].agg(["sum", "size"]).rename(columns={"sum": "s", "size": "n"})
        per_fold = (
            df.groupby(keys + ["fold"])["y"]
            .agg(["sum", "size"])
            .rename(columns={"sum": "fs", "size": "fn"})
        )
        t = df[keys].merge(total, left_on=keys, right_index=True, how="left")
        f = df[keys + ["fold"]].merge(
            per_fold, left_on=keys + ["fold"], right_index=True, how="left"
        )
        sums[name] = ((t["s"] - f["fs"]).to_numpy(), (t["n"] - f["fn"]).to_numpy())
    area = AreaTables(
        tables={}, global_mean=g, counties=sorted(df["county"].dropna().unique().tolist())
    )
    return _finish(_combine(df, sums, g), area)


def _finish(df: pd.DataFrame, area: AreaTables) -> pd.DataFrame:
    df["property_type"] = pd.Categorical(df["property_type"], categories=["D", "S", "T", "F"])
    df["county"] = pd.Categorical(df["county"], categories=area.counties)
    return df
