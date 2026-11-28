"""The modelling table: one row per eligible sale, with no address fields.

Joins each sale to its matched certificate (attributes from the latest certificate lodged on or
before the sale) and to its postcode geography. `property_id` is a hash of postcode and address,
so repeat sales of the same property can be linked without carrying the address.

A development sample keeps every sale of 1 in `SAMPLE_EVERY` properties, so repeat-sale
histories stay whole.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from property_price.config import Settings
from property_price.geo import paths as geo_paths

SAMPLE_EVERY = 40


def paths(settings: Settings) -> dict[str, Path]:
    wh = settings.warehouse.parent
    return {"table": wh / "model_base.parquet", "sample": wh / "model_base_sample.parquet"}


def build(settings: Settings) -> pd.DataFrame:
    p = paths(settings)
    geo = geo_paths(settings)["table"].as_posix()
    con = duckdb.connect(str(settings.warehouse), read_only=True)
    try:
        con.execute(f"""CREATE TEMP TABLE base AS
            SELECT s.transaction_id, s.price, s.sale_date, s.property_type, s.old_new,
                   s.duration, s.postcode, s.outward,
                   s.outward || ' ' || substr(split_part(s.postcode, ' ', 2), 1, 1) AS sector,
                   s.district, s.county,
                   md5(concat_ws('|', a.postcode, a.saon, a.paon, a.street)) AS property_id,
                   e.match_status, e.epc_floor_area, e.epc_rooms, e.epc_age_band,
                   e.epc_built_form, e.epc_property_type, e.epc_energy_rating,
                   e.epc_floor_level,
                   date_diff('day', TRY_CAST(e.epc_lodgement_date AS DATE), s.sale_date)
                       AS epc_age_days,
                   g.lat, g.lon, g.easting, g.northing, g.lsoa, g.msoa, g.local_authority,
                   g.region, g.country, g.rural_urban, g.area_class, g.imd_percentile
            FROM sales s
            JOIN sale_addresses a USING (transaction_id)
            LEFT JOIN sale_epc e USING (transaction_id)
            LEFT JOIN read_parquet('{geo}') g ON g.postcode = s.postcode""")
        con.execute(f"COPY base TO '{p['table'].as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
        con.execute(f"""COPY (SELECT * FROM base WHERE abs(hash(property_id)) % {SAMPLE_EVERY} = 0)
            TO '{p["sample"].as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
        summary = con.execute("""SELECT count(*) AS sales,
                count(DISTINCT property_id) AS properties,
                round(100 * avg((match_status = 'matched')::INT), 1) AS epc_matched_pct,
                round(100 * avg((lat IS NOT NULL)::INT), 2) AS coordinates_pct,
                round(100 * avg((imd_percentile IS NOT NULL)::INT), 2) AS deprivation_pct
            FROM base""").df()
    finally:
        con.close()
    settings.outputs.mkdir(parents=True, exist_ok=True)
    summary.to_csv(settings.outputs / "model_base_summary.csv", index=False)
    return summary
