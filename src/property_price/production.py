"""The model served by the API.

`train` fits the point model, the range models and the area tables on the latest window (the
five years before the first month with no sales in the data) and saves a bundle:

    models/<version>/
        point.txt, q_low.txt, q_high.txt    LightGBM models
        lookup.duckdb                       postcodes, area level tables, index, priors
        metadata.json                       origin, features, categories, settings, checksums

`Predictor` loads a bundle and estimates one property at a time. It builds the same feature
columns as the backtest (dataset._add_static and levels.encode), so training and serving share
one code path. Lookups are DuckDB queries on the bundle file, which keeps memory low.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from property_price import dataset, hpi, levels, monitor, ranges
from property_price.config import Settings
from property_price.download import sha256_of

BUNDLE_FORMAT = 1
FIRST_INDEX_MONTH = pd.Timestamp(hpi.START)  # the price index starts here
POSTCODE = re.compile(r"^([A-Z]{1,2}[0-9][A-Z0-9]?) ?([0-9][A-Z]{2})$")
TYPE_FORM = {"Flat": "F", "Maisonette": "F"}

# Feature groups for explanations.
GROUPS = [
    ("previous sale", ("prev_real", "years_since_prev", "n_prev_sales")),
    ("floor area and rooms", ("log_floor_area", "rooms", "lvl_ppsqm_")),
    ("age and energy rating", ("build_year", "energy_rating", "epc_years_before_sale")),
    (
        "type, tenure and floor",
        (
            "property_type",
            "built_form",
            "new_build",
            "leasehold",
            "floor_level",
            "top_floor",
            "basement",
            "epc_type_conflict",
        ),
    ),
    (
        "location",
        (
            "lvl_",
            "n_",
            "easting",
            "northing",
            "rot_",
            "region_key",
            "rural_urban",
            "area_group",
            "imd_percentile",
        ),
    ),
    ("month of sale", ("month_of_year",)),
]


def feature_group(name: str) -> str:
    for group, prefixes in GROUPS:
        if any(name == p or name.startswith(p) for p in prefixes):
            return group
    return "other"


def normalise_postcode(text: str) -> str | None:
    v = re.sub(r"\s+", "", str(text).upper())
    m = POSTCODE.match(v)
    return f"{m.group(1)} {m.group(2)}" if m else None


def latest_origin(base_path: str) -> date:
    """The first day of the month after the latest sale in the modelling table."""
    con = duckdb.connect()
    last = con.execute("SELECT max(sale_date) FROM read_parquet(?)", [base_path]).fetchone()[0]
    con.close()
    return date(last.year + last.month // 12, last.month % 12 + 1, 1)


def _postcode_table(settings: Settings, base_path: str) -> str:
    """SQL for the postcode lookup: ONS geography plus the Price Paid district and county most
    often recorded for the postcode (or, for postcodes with no sales, its local authority)."""
    geo = settings.warehouse.parent / "postcodes.parquet"
    return f"""
        WITH sales AS (
            SELECT postcode, local_authority, district, county FROM read_parquet('{base_path}')),
        by_pc AS (SELECT postcode, mode(district) AS district, mode(county) AS county
                  FROM sales GROUP BY postcode),
        by_la AS (SELECT local_authority, mode(district) AS district, mode(county) AS county
                  FROM sales GROUP BY local_authority)
        SELECT g.postcode,
               split_part(g.postcode, ' ', 1) AS outward,
               split_part(g.postcode, ' ', 1) || ' ' ||
                   substr(split_part(g.postcode, ' ', 2), 1, 1) AS sector,
               coalesce(p.district, l.district) AS district,
               coalesce(p.county, l.county) AS county,
               g.lsoa, g.msoa, g.local_authority, g.region, g.country, g.rural_urban,
               g.area_class, g.imd_percentile, g.easting, g.northing, g.terminated
        FROM read_parquet('{geo.as_posix()}') g
        LEFT JOIN by_pc p USING (postcode)
        LEFT JOIN by_la l USING (local_authority)
        ORDER BY g.postcode"""


def train(
    settings: Settings, base_path: Path | None = None, origin: date | None = None, n_jobs: int = -1
) -> Path:
    b = settings.backtest
    base = str(base_path or settings.warehouse.parent / "model_base.parquet")
    origin = origin or latest_origin(base)
    t0 = time.time()
    history = dataset.load_history(base)
    frame = dataset.build(base, origin, b.window_years, 0, hpi.repeat_pairs(history), history)
    del history
    print(
        f"production frame: {len(frame.fit):,} sales before {origin} ({time.time() - t0:.0f}s)",
        flush=True,
    )
    point = lgb.LGBMRegressor(
        **settings.model_params, random_state=20261127, n_jobs=n_jobs, verbose=-1
    ).fit(frame.fit[frame.features], frame.fit["real_y"])
    rng = ranges.fit(frame, n_jobs)
    k = origin.year * 12 + origin.month - 1 - 12
    recent = frame.fit[frame.fit["sale_date"] >= pd.Timestamp(k // 12, k % 12 + 1, 1)]
    drift_reference = monitor.reference(recent, point.predict(recent[frame.features]))
    print(f"models fitted ({time.time() - t0:.0f}s)", flush=True)

    version = f"{origin:%Y-%m}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    out = settings.root / "models" / version
    out.mkdir(parents=True)
    point.booster_.save_model(str(out / "point.txt"))
    rng.low_model.booster_.save_model(str(out / "q_low.txt"))
    rng.high_model.booster_.save_model(str(out / "q_high.txt"))

    con = duckdb.connect(str(out / "lookup.duckdb"))
    con.execute(f"CREATE TABLE postcodes AS {_postcode_table(settings, base)}")
    con.execute("CREATE UNIQUE INDEX postcodes_pk ON postcodes(postcode)")
    con.register("index_df", frame.index.table)
    con.execute("CREATE TABLE price_index AS SELECT * FROM index_df")
    chains = []
    for t in frame.level_tables:
        name = t.chain.name
        for level, table in t.tables.items():
            con.register("tmp", table)
            con.execute(f"CREATE TABLE lvl_{name}_{level} AS SELECT * FROM tmp")
            con.unregister("tmp")
        if isinstance(t.prior, float):
            prior = {"value": t.prior}
        else:
            prior = {"table": f"prior_{name}"}
            con.register("tmp", t.prior)
            con.execute(f"CREATE TABLE prior_{name} AS SELECT * FROM tmp")
            con.unregister("tmp")
        chains.append({"chain": asdict(t.chain), "target": t.target, "prior": prior})
    con.close()

    raw = settings.raw_dir / "pp-complete.csv"
    meta = {
        "bundle_format": BUNDLE_FORMAT,
        "version": version,
        "origin": origin.isoformat(),
        "index_last_month": frame.index.last_month,
        "fitting_sales": len(frame.fit),
        "window_years": b.window_years,
        "features": frame.features,
        "categorical": frame.categories,
        "chains": chains,
        "range_adjustment": rng.adjustment,
        "range_calibration_sales": rng.calibration_sales,
        "drift_reference": drift_reference,
        "model_params": settings.model_params,
        "model_settings": settings.model_source,
        "price_paid_sha256": sha256_of(raw) if raw.exists() else None,
        "trained_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": round(time.time() - t0),
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"bundle written to {out} ({time.time() - t0:.0f}s)", flush=True)
    return out


class Declined(Exception):
    """The service will not estimate this property; the message says why."""


class Predictor:
    def __init__(self, bundle: Path):
        self.bundle = Path(bundle)
        self.meta = json.loads((self.bundle / "metadata.json").read_text(encoding="utf-8"))
        if self.meta["bundle_format"] != BUNDLE_FORMAT:
            raise ValueError("bundle format not supported by this version of the code")
        # Seconds taken by each part of the load, logged by the service (cold starts on Lambda).
        self.load_seconds: dict[str, float] = {}
        self._pool: ThreadPoolExecutor | None = None
        self._primed = False
        t = time.perf_counter()
        for name in ("point", "q_low", "q_high"):
            setattr(self, name, lgb.Booster(model_file=str(self.bundle / f"{name}.txt")))
            t = self._timed(name, t)
        self.con = duckdb.connect(str(self.bundle / "lookup.duckdb"), read_only=True)
        self.index = hpi.Index(self.con.execute("SELECT * FROM price_index").df())
        self.features = self.meta["features"]
        self.origin = date.fromisoformat(self.meta["origin"])
        self.chains = []
        for c in self.meta["chains"]:
            spec = c["chain"]
            chain = levels.Chain(spec["name"], tuple(spec["levels"]), tuple(spec["by"]))
            prior = c["prior"]
            prior_value = (
                prior["value"]
                if "value" in prior
                else self.con.execute(f"SELECT * FROM {prior['table']}").df()
            )
            self.chains.append((chain, c["target"], prior_value))
        self._timed("lookup", t)

    def contributions(self, x: pd.DataFrame) -> np.ndarray:
        """SHAP contributions of the point model (one column per feature, then the expected
        value), in log price. TreeSHAP values add up over trees, so the trees are split into
        chunks that are explained in parallel threads (LightGBM releases the GIL) and summed.
        For one row this is the slow part of an estimate; the result equals the whole-model
        `predict(pred_contrib=True)` up to floating-point rounding."""
        workers = int(os.environ.get("PROPERTY_PRICE_EXPLAIN_THREADS", os.cpu_count() or 1))
        n = self.point.current_iteration()
        if workers <= 1 or n < 2 * workers:
            return self.point.predict(x, pred_contrib=True)
        edges = np.linspace(0, n, workers + 1).astype(int)

        def part(start: int, stop: int) -> np.ndarray:
            return self.point.predict(
                x,
                pred_contrib=True,
                start_iteration=start,
                num_iteration=stop - start,
                num_threads=1,
            )

        if self._pool is None:
            # On a newly loaded booster, parallel calls with different tree ranges can use each
            # other's range: measured, the first parallel call after loading was wrong every time
            # and later calls never were. Running each chunk once in turn first avoids it.
            for start, stop in zip(edges[:-1], edges[1:], strict=True):
                part(start, stop)
            self._pool = ThreadPoolExecutor(workers, thread_name_prefix="contrib")
        total = np.sum(list(self._pool.map(part, edges[:-1], edges[1:])), axis=0)
        # Contributions add up to the raw prediction; if the split result does not, explain the
        # whole model in one call instead.
        if not np.allclose(total.sum(axis=1), self.point.predict(x), rtol=0, atol=1e-6):
            total = self.point.predict(x, pred_contrib=True)
        return total

    def prime(self) -> float:
        """Run one explanation for a known postcode so the first visitor does not pay for it. The
        first `contributions` call explains each chunk of trees in turn before using threads
        (see above); measured on Lambda, that made the first estimate's explanation about
        7.4 s against 2.7 s afterwards. Returns the seconds taken (0 when already primed)."""
        if self._primed:
            return 0.0
        t = time.perf_counter()
        (postcode,) = self.con.execute("SELECT min(postcode) FROM postcodes").fetchone()
        self.contributions(self.frame({"postcode": postcode, "property_type": "T"})[self.features])
        self._primed = True
        return round(time.perf_counter() - t, 3)

    def _timed(self, part: str, since: float) -> float:
        now = time.perf_counter()
        self.load_seconds[part] = round(now - since, 3)
        return now

    def postcode(self, postcode: str) -> dict:
        pc = normalise_postcode(postcode)
        if pc is None:
            raise Declined("not a valid UK postcode")
        row = self.con.execute("SELECT * FROM postcodes WHERE postcode = ?", [pc]).df()
        if row.empty:
            raise Declined("postcode not found in England or Wales")
        return row.iloc[0].to_dict()

    def _tables(self, rows: pd.DataFrame, chain: levels.Chain, target: str, prior):
        """The rows of each level table that `rows` need (one query per level)."""
        t = levels.Tables(chain, target, prior)
        for level in chain.levels:
            keys = [level, *chain.by]
            wanted = rows[keys].astype(str).drop_duplicates()
            self.con.register("wanted", wanted)
            cols = ", ".join(f'"{k}"' for k in keys)
            t.tables[level] = self.con.execute(
                f"SELECT t.* FROM lvl_{chain.name}_{level} t JOIN wanted USING ({cols})"
            ).df()
            self.con.unregister("wanted")
            for k in keys:  # match the dtypes used when the table was built
                t.tables[level][k] = t.tables[level][k].astype(str)
        return t

    def features_for(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Feature rows for sales or requests in the model-base layout (geography included,
        previous-sale columns prev_real, years_since_prev, n_prev_sales already set)."""
        rows = rows.copy()
        for col in (
            "epc_floor_area",
            "epc_rooms",
            "epc_age_days",
            "easting",
            "northing",
            "imd_percentile",
        ):
            rows[col] = pd.to_numeric(rows[col], errors="coerce").astype(float)
        rows["sale_date"] = pd.to_datetime(rows["sale_date"])
        rows["m"] = hpi.month_number(rows["sale_date"])
        rows["region_key"] = hpi.region_key(rows["country"], rows["region"])
        rows = dataset._add_static(rows)
        for key in ("property_type", "district", "outward", "sector", "msoa", "lsoa", "postcode"):
            rows[key] = rows[key].astype(str)
        for chain, target, prior in self.chains:
            rows = rows.join(levels.encode(rows, self._tables(rows, chain, target, prior)))
        for col, cats in self.meta["categorical"].items():
            rows[col] = pd.Categorical(rows[col].astype(str), categories=cats)
        return rows

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Estimate and 80% range (prices) for feature rows from `features_for`."""
        x = rows[self.features]
        now = self.index.value(
            rows["region_key"].astype(str), np.full(len(rows), self.index.last_month)
        )
        adj = self.meta["range_adjustment"]
        widen = np.array([adj.get(t, adj["all"]) for t in rows["property_type"].astype(str)])
        lo, hi = self.q_low.predict(x), self.q_high.predict(x)
        hi = np.maximum(hi, lo)
        return pd.DataFrame(
            {
                "estimate": np.exp(self.point.predict(x) + now),
                "range_low": np.exp(lo - widen + now),
                "range_high": np.exp(hi + widen + now),
            },
            index=rows.index,
        )

    def frame(self, q: dict) -> pd.DataFrame:
        """One feature row for a request (see service.EstimateRequest for the fields)."""
        g = self.postcode(q["postcode"])
        matched = any(
            q.get(k) is not None
            for k in ("floor_area", "rooms", "build_year", "energy_rating", "built_form")
        )
        ptype = q["property_type"]
        row = pd.DataFrame(
            [
                {
                    **g,
                    "transaction_id": "request",
                    "pid": 0,
                    "price": np.nan,
                    "sale_date": pd.Timestamp(self.origin),
                    "property_type": ptype,
                    "old_new": "Y" if q.get("new_build") else "N",
                    "duration": "L" if q.get("tenure") == "leasehold" else "F",
                    "match_status": "matched" if matched else "unmatched",
                    "epc_floor_area": q.get("floor_area"),
                    "epc_rooms": q.get("rooms"),
                    "epc_age_band": None,
                    "epc_built_form": q.get("built_form"),
                    "epc_property_type": "Flat" if ptype == "F" else "House",
                    "epc_energy_rating": q.get("energy_rating"),
                    "epc_floor_level": None,
                    "epc_age_days": 0.0 if matched else np.nan,
                }
            ]
        )
        prev_price, prev_date = q.get("previous_price"), q.get("previous_sale_date")
        if (prev_price is None) != (prev_date is None):
            raise Declined("give both the previous sale price and its date, or neither")
        if prev_price is not None:
            when = pd.Timestamp(prev_date)
            if when < FIRST_INDEX_MONTH:
                raise Declined(
                    "the previous sale must be in 1995 or later, when the price index starts"
                )
            if when >= pd.Timestamp(self.origin):
                raise Declined("the previous sale must be before the model's data ends")
            region = hpi.region_key(row["country"], row["region"])
            index_then = self.index.value(region, hpi.month_number([when]))
            row["prev_real"] = np.log(float(prev_price)) - index_then
            row["years_since_prev"] = (pd.Timestamp(self.origin) - when).days / 365.25
            row["n_prev_sales"] = 1.0
        else:
            row["prev_real"], row["years_since_prev"], row["n_prev_sales"] = np.nan, np.nan, 0.0
        row = self.features_for(row)
        if q.get("build_year"):
            row["build_year"] = float(q["build_year"])
        if q.get("floor_level") is not None:
            row["floor_level"] = float(q["floor_level"])
        return row

    def estimate(self, q: dict) -> dict:
        t0 = time.perf_counter()
        row = self.frame(q)
        if float(np.expm1(row["n_all_outward"].iloc[0])) < 1:
            raise Declined("no sales in this postcode area in the last five years")
        t1 = time.perf_counter()
        out = self.predict(row).iloc[0]
        now = self.index.value(row["region_key"].astype(str), np.array([self.index.last_month]))
        t2 = time.perf_counter()
        contrib = self.contributions(row[self.features])[0]
        t3 = time.perf_counter()
        effects: dict[str, float] = {}
        for name, value in zip(self.features, contrib[:-1], strict=True):
            effects[feature_group(name)] = effects.get(feature_group(name), 0.0) + float(value)
        return {
            "estimate": float(out["estimate"]),
            "range_low": float(out["range_low"]),
            "range_high": float(out["range_high"]),
            "explanation": {
                k: round(100 * float(np.expm1(v)), 1)
                for k, v in sorted(effects.items(), key=lambda kv: -abs(kv[1]))
            },
            "baseline": float(np.exp(contrib[-1] + now[0])),
            "sector_sales": int(round(float(np.expm1(row["n_all_sector"].iloc[0])))),
            # ONSPD gives a termination month for retired postcodes, otherwise null.
            "postcode_terminated": bool(pd.notna(row["terminated"].iloc[0])),
            "price_level_month": _month_label(self.index.last_month),
            "model_version": self.meta["version"],
            # Not part of the response: logged by the service.
            "timings_ms": {
                "frame": round(1000 * (t1 - t0), 1),
                "predict": round(1000 * (t2 - t1), 1),
                "explain": round(1000 * (t3 - t2), 1),
            },
        }


def _month_label(month: int) -> str:
    return f"{1995 + month // 12}-{month % 12 + 1:02d}"
