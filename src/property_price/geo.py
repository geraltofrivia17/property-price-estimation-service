"""Postcode geography from the ONS Postcode Directory (ONSPD), England and Wales only.

Kept per postcode: latitude and longitude, British National Grid easting and northing, 2021
LSOA and MSOA, local authority, region, country, 2021 rural-urban class, 2021 output area
classification and the 2025 deprivation rank, turned into a percentile within each country
(England and Wales are ranked separately). Terminated postcodes are kept, because older sales
use them.

Licence: Open Government Licence v3.0, with these attributions:
Contains OS data © Crown copyright and database right 2026.
Contains Royal Mail data © Royal Mail copyright and database right 2026.
Source: Office for National Statistics licensed under the Open Government Licence v.3.0.
Northern Ireland postcodes are not used.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

from property_price.config import Settings

ONSPD_ZIP = "ONSPD_AUG_2026.zip"
ONSPD_MEMBER = "Data/ONSPD_AUG_2026_UK.csv"
COUNTRIES = {"E92000001": "England", "W92000004": "Wales"}


def paths(settings: Settings) -> dict[str, Path]:
    raw = settings.raw_dir / "onspd"
    return {
        "zip": raw / ONSPD_ZIP,
        "csv": raw / Path(ONSPD_MEMBER).name,
        "table": settings.warehouse.parent / "postcodes.parquet",
    }


def extract(settings: Settings) -> Path:
    p = paths(settings)
    with zipfile.ZipFile(p["zip"]) as z:
        info = z.getinfo(ONSPD_MEMBER)
        if not (p["csv"].exists() and p["csv"].stat().st_size == info.file_size):
            with z.open(info) as src, open(p["csv"], "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
    return p["csv"]


def stage(settings: Settings, csv: Path | None = None) -> pd.DataFrame:
    p = paths(settings)
    csv = csv or p["csv"]
    countries = ", ".join(f"'{c}'" for c in COUNTRIES)
    p["table"].parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"""CREATE TABLE pc AS
        SELECT upper(trim(pcds)) AS postcode,
               CASE WHEN gridind = '9' THEN NULL ELSE TRY_CAST(lat AS DOUBLE) END AS lat,
               CASE WHEN gridind = '9' THEN NULL ELSE TRY_CAST(long AS DOUBLE) END AS lon,
               CASE WHEN gridind = '9' THEN NULL ELSE TRY_CAST(east1m AS DOUBLE) END AS easting,
               CASE WHEN gridind = '9' THEN NULL ELSE TRY_CAST(north1m AS DOUBLE) END AS northing,
               lsoa21cd AS lsoa, msoa21cd AS msoa, lad26cd AS local_authority,
               rgn26cd AS region, ctry26cd AS country, ruc21ind AS rural_urban,
               oac21ind AS area_class, nullif(TRY_CAST(imd25ind AS INTEGER), 0) AS imd_rank,
               nullif(trim(doterm), '') AS terminated
        FROM read_csv('{csv.as_posix()}', header=true, all_varchar=true)
        WHERE ctry26cd IN ({countries})""")
    con.execute(f"""COPY (
        SELECT * EXCLUDE (imd_rank),
               round(imd_rank / max(imd_rank) OVER (PARTITION BY country), 4) AS imd_percentile
        FROM pc) TO '{p["table"].as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
    summary = con.execute("""SELECT country, count(*) AS postcodes,
            count(*) FILTER (WHERE terminated IS NOT NULL) AS terminated,
            count(*) FILTER (WHERE lat IS NULL) AS no_coordinates,
            count(*) FILTER (WHERE imd_rank IS NULL) AS no_deprivation_rank
        FROM pc GROUP BY 1 ORDER BY 1""").df()
    con.close()
    return summary


def coverage(settings: Settings) -> pd.DataFrame:
    """Share of eligible sales whose postcode is in ONSPD, with coordinates, by year."""
    table = paths(settings)["table"].as_posix()
    con = duckdb.connect(str(settings.warehouse), read_only=True)
    out = con.execute(f"""SELECT year(s.sale_date) AS year, count(*) AS sales,
            round(100 * avg((g.postcode IS NOT NULL)::INT), 2) AS postcode_found_pct,
            round(100 * avg((g.lat IS NOT NULL)::INT), 2) AS coordinates_pct
        FROM sales s LEFT JOIN read_parquet('{table}') g USING (postcode)
        GROUP BY 1 ORDER BY 1""").df()
    con.close()
    settings.outputs.mkdir(parents=True, exist_ok=True)
    out.to_csv(settings.outputs / "geo_coverage.csv", index=False)
    return out
