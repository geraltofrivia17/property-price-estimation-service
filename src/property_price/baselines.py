"""Median-price baselines, fitted on the training window only.

B0: median training price by property type.
B1: median training price by outward postcode and property type, used when the area has at least
    `min_area_sales` training sales; otherwise district and type, otherwise type only.
The final window is not scored here; it is kept for the last check of the chosen model.
"""

from __future__ import annotations

import duckdb
import pandas as pd

from property_price.config import Settings
from property_price.metrics import price_errors
from property_price.windows import window_case

SCORED_WINDOWS = ("validation", "test")
FOCUS_COUNTY = "SOUTH YORKSHIRE"
TYPE_LABELS = {"D": "detached", "S": "semi-detached", "T": "terraced", "F": "flat"}


def predict(con: duckdb.DuckDBPyConnection, settings: Settings) -> pd.DataFrame:
    n = settings.min_area_sales
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE w AS SELECT *, {window_case(settings)} AS win FROM sales"
    )
    con.execute("CREATE OR REPLACE TEMP TABLE tr AS SELECT * FROM w WHERE win = 'train'")
    con.execute("""CREATE OR REPLACE TEMP TABLE m_type AS
        SELECT property_type, median(price) p FROM tr GROUP BY 1""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE m_dist AS
        SELECT district, property_type, median(price) p
        FROM tr GROUP BY ALL HAVING count(*) >= {n}""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE m_area AS
        SELECT outward, property_type, median(price) p
        FROM tr GROUP BY ALL HAVING count(*) >= {n}""")
    windows = ", ".join(f"'{w}'" for w in SCORED_WINDOWS)
    return con.execute(f"""SELECT w.transaction_id, w.win AS window, w.price, w.property_type,
            w.county, t.p AS b0,
            coalesce(a.p, d.p, t.p) AS b1,
            CASE WHEN a.p IS NOT NULL THEN 'outward' WHEN d.p IS NOT NULL THEN 'district'
                 ELSE 'type' END AS b1_level
        FROM w JOIN m_type t USING (property_type)
        LEFT JOIN m_area a USING (outward, property_type)
        LEFT JOIN m_dist d USING (district, property_type)
        WHERE w.win IN ({windows})""").df()


def score(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for window in SCORED_WINDOWS:
        part = pred[pred["window"] == window]
        groups = {
            "England and Wales": part,
            "South Yorkshire": part[part["county"] == FOCUS_COUNTY],
        }
        for t, label in TYPE_LABELS.items():
            groups[f"England and Wales, {label}"] = part[part["property_type"] == t]
        for baseline in ("b0", "b1"):
            for group, g in groups.items():
                if len(g):
                    rows.append(
                        {
                            "baseline": baseline,
                            "window": window,
                            "group": group,
                            **price_errors(g["price"], g[baseline]),
                        }
                    )
    return pd.DataFrame(rows)


def run(settings: Settings, log_to_mlflow: bool = True) -> pd.DataFrame:
    con = duckdb.connect(str(settings.warehouse), read_only=True)
    try:
        pred = predict(con, settings)
        train_n = con.execute("SELECT count(*) FROM tr").fetchall()[0][0]
    finally:
        con.close()
    results = score(pred)
    levels = pred[pred["window"] == "validation"]["b1_level"].value_counts(normalize=True)
    settings.outputs.mkdir(parents=True, exist_ok=True)
    results.round(2).to_csv(settings.outputs / "baseline_results.csv", index=False)
    if log_to_mlflow:
        from property_price.tracking import log_baselines

        log_baselines(settings, results, train_n=int(train_n), b1_levels=levels.to_dict())
    return results
