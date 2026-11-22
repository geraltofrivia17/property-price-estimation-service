"""Load the raw Price Paid files into DuckDB, keep eligible sales and log every exclusion.

The published files have no header row; the column order follows HM Land Registry's guidance.
Address fields (house number, flat, street, locality) are read but not kept in the sales table:
the model works from the postcode area, and addresses are not needed or published.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from property_price.config import Settings

COLUMNS = {
    "transaction_id": "VARCHAR",
    "price": "BIGINT",
    "date_of_transfer": "VARCHAR",
    "postcode": "VARCHAR",
    "property_type": "VARCHAR",
    "old_new": "VARCHAR",
    "duration": "VARCHAR",
    "paon": "VARCHAR",
    "saon": "VARCHAR",
    "street": "VARCHAR",
    "locality": "VARCHAR",
    "town_city": "VARCHAR",
    "district": "VARCHAR",
    "county": "VARCHAR",
    "ppd_category": "VARCHAR",
    "record_status": "VARCHAR",
}


def _sql_list(values) -> str:
    return ", ".join(f"'{v}'" for v in values)


def exclusion_case(settings: Settings) -> str:
    """The first rule a sale fails, in a fixed order; NULL for an eligible sale."""
    return f"""CASE
        WHEN record_status IS DISTINCT FROM 'A' THEN 'record status not A'
        WHEN ppd_category IS DISTINCT FROM '{settings.ppd_category}' THEN 'category B sale'
        WHEN property_type NOT IN ({_sql_list(settings.property_types)}) THEN 'property type other'
        WHEN postcode IS NULL OR trim(postcode) = '' THEN 'no postcode'
        WHEN price < {settings.min_price} THEN 'price below {settings.min_price}'
        ELSE NULL END"""


def connect(settings: Settings) -> duckdb.DuckDBPyConnection:
    settings.warehouse.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(settings.warehouse))


def build(settings: Settings, files: list[Path] | None = None) -> dict:
    files = files or [settings.raw_dir / f"pp-{y}.csv" for y in settings.years]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"raw files missing, run download first: {missing}")
    con = connect(settings)
    paths = "[" + ", ".join(f"'{f.as_posix()}'" for f in files) + "]"
    con.execute(f"""CREATE OR REPLACE TABLE raw_sales AS
        SELECT *, regexp_extract(filename, '(pp-[0-9]{{4}})', 1) AS source_file
        FROM read_csv({paths}, header=false, columns={COLUMNS}, quote='"', filename=true)""")
    con.execute(f"""CREATE OR REPLACE TABLE classified AS
        SELECT *, CAST(substr(date_of_transfer, 1, 10) AS DATE) AS sale_date,
               {exclusion_case(settings)} AS exclusion_reason
        FROM raw_sales""")
    con.execute("""CREATE OR REPLACE TABLE sales AS
        SELECT transaction_id, price, sale_date, upper(trim(postcode)) AS postcode,
               split_part(upper(trim(postcode)), ' ', 1) AS outward,
               property_type, old_new, duration, town_city, district, county, source_file
        FROM classified WHERE exclusion_reason IS NULL""")
    con.execute("""CREATE OR REPLACE TABLE exclusions AS
        SELECT exclusion_reason AS reason, count(*) AS sales
        FROM classified WHERE exclusion_reason IS NOT NULL GROUP BY 1 ORDER BY 2 DESC""")
    summary = con.execute("""SELECT source_file, count(*) AS rows_read,
            count(*) FILTER (WHERE exclusion_reason IS NULL) AS eligible,
            min(sale_date) AS first_sale, max(sale_date) AS last_sale
        FROM classified GROUP BY 1 ORDER BY 1""").df()
    exclusions = con.execute("SELECT * FROM exclusions").df()
    checks = run_checks(con, settings)
    con.execute("DROP TABLE classified")
    con.execute("DROP TABLE raw_sales")
    con.close()
    out = settings.outputs
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "staging_summary.csv", index=False)
    exclusions.to_csv(out / "exclusions.csv", index=False)
    checks.to_csv(out / "data_checks.csv", index=False)
    return {"summary": summary, "exclusions": exclusions, "checks": checks}


def run_checks(con: duckdb.DuckDBPyConnection, settings: Settings) -> pd.DataFrame:
    """Checks on the classified rows and the eligible sales. Each returns pass or fail."""
    types = _sql_list(settings.property_types)
    queries = {
        "every row read is either eligible or excluded once": """SELECT
            (SELECT count(*) FROM classified) = (SELECT count(*) FROM sales)
            + (SELECT coalesce(sum(sales), 0) FROM exclusions)""",
        "transaction ids are unique": """SELECT count(*) = count(DISTINCT transaction_id)
            FROM classified""",
        "every sale date parsed": """SELECT count(*) FILTER (WHERE sale_date IS NULL) = 0
            FROM classified""",
        "sale dates fall in their file's year": """SELECT count(*) FILTER (
            WHERE strftime(sale_date, '%Y') <> substr(source_file, 4, 4)) = 0 FROM classified""",
        f"eligible prices are at least {settings.min_price}": f"""SELECT
            count(*) FILTER (WHERE price < {settings.min_price}) = 0 FROM sales""",
        "eligible property types are D, S, T or F": f"""SELECT
            count(*) FILTER (WHERE property_type NOT IN ({types})) = 0 FROM sales""",
        "every eligible sale has an outward postcode": """SELECT
            count(*) FILTER (WHERE outward IS NULL OR outward = '') = 0 FROM sales""",
        "every eligible sale has a district and county": """SELECT
            count(*) FILTER (WHERE district IS NULL OR county IS NULL) = 0 FROM sales""",
    }
    rows = []
    for name, sql in queries.items():
        ok = bool(con.execute(sql).fetchall()[0][0])
        rows.append({"check": name, "result": "pass" if ok else "fail"})
    return pd.DataFrame(rows)
