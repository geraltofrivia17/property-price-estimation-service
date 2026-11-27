"""Energy Performance Certificates (domestic, England and Wales): unpack and stage.

The bulk download is one zip with a certificates file and a recommendations file per year.
Only the certificates are used. A compact Parquet table keeps the property attributes needed
for modelling, plus the address and postcode fields needed to match certificates to sales.

Licence: certificate data is under the Open Government Licence; the address and postcode
fields are not. They are kept only in data/warehouse (ignored by git) for matching, and never
written to outputs, models or the repository.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

from property_price.config import Settings

ADDRESS_COLUMNS = ["address1", "address2", "address3", "address", "postcode", "posttown"]
ATTRIBUTE_COLUMNS = [
    "certificate_number",
    "lodgement_date",
    "inspection_date",
    "uprn",
    "uprn_source",
    "local_authority",
    "property_type",
    "built_form",
    "total_floor_area",
    "number_habitable_rooms",
    "number_heated_rooms",
    "construction_age_band",
    "current_energy_rating",
    "current_energy_efficiency",
    "floor_level",
    "flat_top_storey",
    "flat_storey_count",
    "extension_count",
    "mains_gas_flag",
    "main_fuel",
    "tenure",
    "transaction_type",
    "report_type",
]
CERTIFICATE_FILE = re.compile(r"(^|/)certificates-(\d{4})\.csv$")


def paths(settings: Settings) -> dict[str, Path]:
    raw = settings.raw_dir / "epc"
    return {
        "zip": raw / "domestic-csv.zip",
        "extracted": raw / "certificates",
        "table": settings.warehouse.parent / "epc_certificates.parquet",
    }


def extract(settings: Settings) -> list[Path]:
    """Unpack the yearly certificates files only; already unpacked files of the right size stay."""
    p = paths(settings)
    p["extracted"].mkdir(parents=True, exist_ok=True)
    out = []
    with zipfile.ZipFile(p["zip"]) as z:
        for info in z.infolist():
            if not CERTIFICATE_FILE.search(info.filename):
                continue
            target = p["extracted"] / Path(info.filename).name
            if not (target.exists() and target.stat().st_size == info.file_size):
                with z.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 22)
                print(f"unpacked {target.name} ({info.file_size:,} bytes)")
            out.append(target)
    if not out:
        raise FileNotFoundError("no certificates-YYYY.csv files in the EPC zip")
    return sorted(out)


def stage(settings: Settings, files: list[Path] | None = None) -> pd.DataFrame:
    """Write the compact certificate table and return a profile of it."""
    p = paths(settings)
    files = files or sorted(p["extracted"].glob("certificates-*.csv"))
    file_list = "[" + ", ".join(f"'{f.as_posix()}'" for f in files) + "]"
    keep = ", ".join(ATTRIBUTE_COLUMNS + ADDRESS_COLUMNS)
    p["table"].parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"""COPY (
        SELECT {keep}
        FROM read_csv({file_list}, header=true, all_varchar=true, union_by_name=true,
                      quote='"', escape='"')
    ) TO '{p["table"].as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
    profile = con.execute(f"""SELECT
        substr(lodgement_date, 1, 4) AS year,
        count(*) AS certificates,
        round(100 * avg(CASE WHEN TRY_CAST(total_floor_area AS DOUBLE) > 0 THEN 1 ELSE 0 END), 1)
            AS floor_area_pct,
        round(100 * avg(CASE WHEN TRY_CAST(number_habitable_rooms AS DOUBLE) > 0 THEN 1 ELSE 0 END),
            1) AS rooms_pct,
        round(100 * avg(CASE WHEN nullif(trim(uprn), '') IS NOT NULL THEN 1 ELSE 0 END), 1)
            AS uprn_pct,
        round(100 * avg(CASE WHEN nullif(trim(postcode), '') IS NOT NULL THEN 1 ELSE 0 END), 1)
            AS postcode_pct
        FROM read_parquet('{p["table"].as_posix()}') GROUP BY 1 ORDER BY 1""").df()
    con.close()
    settings.outputs.mkdir(parents=True, exist_ok=True)
    profile.to_csv(settings.outputs / "epc_profile.csv", index=False)
    return profile
