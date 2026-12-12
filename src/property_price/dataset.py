"""Feature frames for one backtest origin.

For an origin date T:
- fitting rows: eligible sales in [T - window, T);
- scored rows: sales in [T, T + horizon);
- the house price index uses repeat-sale pairs completed before T only;
- the target for fitting is the "real" log price: log price minus the regional log index in the
  sale month; scored rows are converted back with the index of the last month before T
  (no forecast of market change after T);
- a property's previous sale is used only if it happened before T.

`visible` (optional) narrows what was known at T further, for the publication-delay replay: it
takes a frame of sales and the origin and returns which of them had been published by T.
Hidden sales are removed from the fitting rows, the repeat-sale pairs behind the index and the
previous-sale history. Scored rows are never filtered.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from property_price import hpi, levels

COLUMNS = """transaction_id, hash(transaction_id) AS tid, price, sale_date, property_type,
    old_new, duration, postcode, outward, sector, district, county, hash(property_id) AS pid,
    match_status, epc_floor_area, epc_rooms, epc_age_band, epc_built_form, epc_property_type,
    epc_energy_rating, epc_floor_level, epc_age_days,
    easting, northing, lsoa, msoa, local_authority, region, country, rural_urban, area_class,
    imd_percentile"""

AREA_CHAINS = [
    levels.Chain("all", ("district", "outward", "sector", "msoa", "lsoa", "postcode")),
    levels.Chain("type", ("district", "outward", "sector", "lsoa"), by=("property_type",)),
]
PPSQM_CHAIN = levels.Chain("ppsqm", ("district", "sector", "lsoa"))

CATEGORICAL = ["property_type", "built_form", "region_key", "rural_urban", "area_group"]
NUMERIC = [
    "new_build",
    "leasehold",
    "month_of_year",
    "log_floor_area",
    "rooms",
    "build_year",
    "energy_rating",
    "floor_level",
    "top_floor",
    "basement",
    "epc_years_before_sale",
    "epc_type_conflict",
    "easting",
    "northing",
    "rot_a",
    "rot_b",
    "imd_percentile",
    "prev_real",
    "years_since_prev",
    "n_prev_sales",
]
RATING = {"A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}


@dataclass
class Frame:
    origin: date
    fit: pd.DataFrame
    score: pd.DataFrame
    features: list[str]
    index: hpi.Index
    level_tables: list[levels.Tables]
    categories: dict[str, list[str]]


# ---------- EPC field parsing ----------


def build_year(band: pd.Series) -> np.ndarray:
    """Approximate construction year from the EPC age band or year."""
    out = np.full(len(band), np.nan)
    for i, v in enumerate(band.astype("string").fillna("").to_numpy()):
        v = v.lower()
        if "before 1900" in v:
            out[i] = 1890
        elif m := re.search(r"(\d{4})\s*-\s*(\d{4})", v):
            out[i] = (int(m.group(1)) + int(m.group(2))) / 2
        elif m := re.search(r"(\d{4})\s*onwards", v):
            out[i] = int(m.group(1)) + 3
        elif m := re.fullmatch(r"\s*(\d{4})\s*", v):
            out[i] = int(m.group(1))
    return out


def floor_level(level: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = level.astype("string").fillna("").str.lower().str.strip()
    num = pd.to_numeric(s.str.extract(r"^(-?\d+)")[0], errors="coerce").to_numpy(dtype=float)
    num = np.where(s.str.startswith("ground"), 0, num)
    num = np.where(s.str.startswith("basement"), -1, num)
    return num, (s == "top floor").to_numpy(int), s.str.startswith("basement").to_numpy(int)


# ---------- loading ----------


def load(base_path: str, start: date, end: date) -> pd.DataFrame:
    con = duckdb.connect()
    df = con.execute(
        f"SELECT {COLUMNS} FROM read_parquet(?) WHERE sale_date >= ? AND sale_date < ?",
        [base_path, start, end],
    ).df()
    con.close()
    return _prepare(df)


def load_history(base_path: str) -> pd.DataFrame:
    """Every sale, with only the columns needed for repeat sales and the index."""
    con = duckdb.connect()
    df = con.execute(
        """SELECT hash(property_id) AS pid, hash(transaction_id) AS tid, sale_date, price,
        old_new, region, country FROM read_parquet(?)""",
        [base_path],
    ).df()
    con.close()
    df = _prepare(df)
    df["region_key"] = df["region_key"].astype("category")
    df["old_new"] = df["old_new"].astype("category")
    return df.drop(columns=["region", "country"])


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    df["m"] = hpi.month_number(df["sale_date"])
    df["region_key"] = hpi.region_key(df["country"], df["region"])
    return df


def _add_static(df: pd.DataFrame) -> pd.DataFrame:
    matched = df["match_status"].eq("matched")
    area = df["epc_floor_area"].where(
        matched & (df["epc_floor_area"] > 10) & (df["epc_floor_area"] < 2000)
    )
    df["log_floor_area"] = np.log(area)
    df["rooms"] = df["epc_rooms"].where(matched & (df["epc_rooms"] > 0) & (df["epc_rooms"] < 50))
    df["build_year"] = np.where(matched, build_year(df["epc_age_band"]), np.nan)
    df["energy_rating"] = df["epc_energy_rating"].map(RATING).where(matched)
    lvl, top, base = floor_level(df["epc_floor_level"])
    df["floor_level"] = np.where(matched, lvl, np.nan)
    df["top_floor"] = np.where(matched, top, 0)
    df["basement"] = np.where(matched, base, 0)
    df["epc_years_before_sale"] = (df["epc_age_days"] / 365.25).where(matched)
    is_flat_epc = df["epc_property_type"].isin(["Flat", "Maisonette"])
    df["epc_type_conflict"] = np.where(
        matched, (is_flat_epc != (df["property_type"] == "F")).astype(int), 0
    )
    df["built_form"] = df["epc_built_form"].where(matched).fillna("unknown")
    df["new_build"] = (df["old_new"] == "Y").astype(int)
    df["leasehold"] = (df["duration"] == "L").astype(int)
    df["month_of_year"] = df["sale_date"].dt.month
    df["rot_a"] = df["easting"] + df["northing"]
    df["rot_b"] = df["easting"] - df["northing"]
    df["area_group"] = df["area_class"].astype("string").str[:1].fillna("unknown")
    df["rural_urban"] = df["rural_urban"].fillna("unknown")
    # Folds are grouped by property, so a sale never informs its own area level through
    # another sale of the same property.
    df["fold"] = pd.util.hash_pandas_object(df["pid"], index=False).to_numpy() % 5
    return df


def _previous_sale(
    history: pd.DataFrame, rows: pd.DataFrame, index: hpi.Index, strictly_before: pd.Series
) -> pd.DataFrame:
    """Latest earlier sale of the same property before each row's cut-off date."""
    h = history[["pid", "sale_date", "price", "m", "region_key"]].sort_values("sale_date")
    h = h.assign(
        prev_real=np.log(h["price"]) - index.value(h["region_key"], h["m"]),
        sale_date=h["sale_date"].astype("datetime64[ns]"),
    )
    cut = pd.to_datetime(strictly_before).astype("datetime64[ns]")
    r = rows[["pid"]].assign(cut=cut.to_numpy(), _i=np.arange(len(rows)))
    r = r.sort_values("cut")
    merged = pd.merge_asof(
        r,
        h.rename(columns={"sale_date": "prev_date"}),
        left_on="cut",
        right_on="prev_date",
        by="pid",
        allow_exact_matches=False,
    )
    counts = pd.merge_asof(
        r,
        h.assign(n=h.groupby("pid").cumcount() + 1)[["pid", "sale_date", "n"]],
        left_on="cut",
        right_on="sale_date",
        by="pid",
        allow_exact_matches=False,
    )
    merged["n_prev_sales"] = counts["n"].fillna(0).to_numpy()
    merged = merged.sort_values("_i")
    out = pd.DataFrame(index=rows.index)
    out["prev_real"] = merged["prev_real"].to_numpy()
    out["years_since_prev"] = (
        (cut.to_numpy() - merged["prev_date"].to_numpy()) / np.timedelta64(1, "D") / 365.25
    )
    out["n_prev_sales"] = merged["n_prev_sales"].to_numpy()
    return out


def build(
    base_path: str,
    origin: date,
    window_years: int,
    horizon_months: int,
    pairs: pd.DataFrame | None,
    history: pd.DataFrame,
    visible: Callable[[pd.DataFrame, date], np.ndarray] | None = None,
) -> Frame:
    start = date(origin.year - window_years, origin.month, 1)
    end_year = origin.year + (origin.month - 1 + horizon_months) // 12
    end_month = (origin.month - 1 + horizon_months) % 12 + 1
    end = date(end_year, end_month, 1)
    history = history[history["sale_date"] < pd.Timestamp(origin)]
    if visible is not None:
        history = history[visible(history, origin)]
        pairs = hpi.repeat_pairs(history)
    if pairs is None:
        raise ValueError("pairs are required unless a visibility rule is given")
    index = hpi.Index(hpi.fit_index(pairs, cutoff=origin))
    rows = _add_static(load(base_path, start, end))
    fit = rows[rows["sale_date"] < pd.Timestamp(origin)].copy()
    if visible is not None:
        fit = fit[visible(fit, origin)].copy()
    score = rows[rows["sale_date"] >= pd.Timestamp(origin)].copy()
    fit["real_y"] = np.log(fit["price"]) - index.value(fit["region_key"], fit["m"])
    fit["ppsqm"] = fit["real_y"] - fit["log_floor_area"]
    score["index_now"] = index.value(score["region_key"], np.full(len(score), index.last_month))
    level_tables = []
    for chain, target in [(c, "real_y") for c in AREA_CHAINS] + [(PPSQM_CHAIN, "ppsqm")]:
        enc_fit, tables = levels.encode_out_of_fold(fit, chain, target)
        level_tables.append(tables)
        fit = fit.join(enc_fit)
        score = score.join(levels.encode(score, tables))
    fit = fit.join(_previous_sale(history, fit, index, fit["sale_date"]))
    score = score.join(
        _previous_sale(history, score, index, pd.Series(pd.Timestamp(origin), index=score.index))
    )
    level_cols = [c for c in fit.columns if c.startswith(("lvl_", "n_")) and c != "n_prev_sales"]
    features = CATEGORICAL + NUMERIC + level_cols
    categories = {}
    for col in CATEGORICAL:
        cats = sorted(set(fit[col].astype(str)))
        categories[col] = cats
        fit[col] = pd.Categorical(fit[col].astype(str), categories=cats)
        score[col] = pd.Categorical(score[col].astype(str), categories=cats)
    return Frame(
        origin=origin,
        fit=fit,
        score=score,
        features=features,
        index=index,
        level_tables=level_tables,
        categories=categories,
    )
