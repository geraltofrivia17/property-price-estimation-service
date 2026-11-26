"""Train, choose and evaluate the price models, and save the bundle the service loads.

Stage 1 (choice): fit on the training window, compare on validation.
Stage 2 (report): refit the chosen settings on training + validation, score the test window once.
The final window is not used here.
"""

from __future__ import annotations

import json
import shutil
import warnings
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from property_price import features as F
from property_price.baselines import FOCUS_COUNTY, TYPE_LABELS
from property_price.config import Settings
from property_price.metrics import price_errors

warnings.filterwarnings("ignore", category=UserWarning)

POINT_PARAMS = dict(
    objective="regression_l1",
    n_estimators=1200,
    learning_rate=0.05,
    num_leaves=127,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
)
QUANTILE_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.1,
    num_leaves=63,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
)
RANGE = (0.10, 0.90)
RIDGE_NUMERIC = [
    "enc_type",
    "enc_district",
    "enc_outward",
    "enc_sector",
    "enc_outward_all",
    "log_n_district",
    "log_n_outward",
    "log_n_sector",
    "new_build",
    "leasehold",
]


# ---------- location lookup shared with the service ----------


def postcode_lookup(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Most common district and county for each sector and outward code in the fitting window."""
    out = {}
    for key in ("sector", "outward"):
        counts = rows.groupby([key, "district", "county"]).size().rename("n").reset_index()
        out[key] = counts.sort_values([key, "n"], ascending=[True, False]).drop_duplicates(key)[
            [key, "district", "county"]
        ]
    return out


def apply_lookup(rows: pd.DataFrame, lookup: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Replace district and county with the lookup values, as the service has to."""
    df = rows.drop(columns=["district", "county"], errors="ignore")
    by_sector = df[["sector"]].merge(lookup["sector"], on="sector", how="left")
    by_outward = df[["outward"]].merge(lookup["outward"], on="outward", how="left")
    df["district"] = by_sector["district"].fillna(by_outward["district"]).to_numpy()
    df["county"] = by_sector["county"].fillna(by_outward["county"]).to_numpy()
    return df


# ---------- models ----------


def fit_point(X: pd.DataFrame, y) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**POINT_PARAMS).fit(X[F.FEATURES], y)


def fit_quantiles(X: pd.DataFrame, y) -> tuple[lgb.LGBMRegressor, lgb.LGBMRegressor]:
    return tuple(
        lgb.LGBMRegressor(objective="quantile", alpha=a, **QUANTILE_PARAMS).fit(X[F.FEATURES], y)
        for a in RANGE
    )


def fit_ridge(X: pd.DataFrame, y):
    design = _ridge_design(X)
    scaler = StandardScaler().fit(design)
    return scaler, Ridge(alpha=1.0).fit(scaler.transform(design), y)


def _ridge_design(X: pd.DataFrame) -> np.ndarray:
    types = pd.get_dummies(X["property_type"], prefix="type").astype(float)
    return np.column_stack([X[RIDGE_NUMERIC].to_numpy(float), types.to_numpy()])


def predict_ridge(model, X: pd.DataFrame) -> np.ndarray:
    scaler, ridge = model
    return ridge.predict(scaler.transform(_ridge_design(X)))


def area_median_b1(fit_rows: pd.DataFrame, rows: pd.DataFrame, n: int) -> np.ndarray:
    """Baseline B1 (median by outward and type, then district and type, then type)."""
    out = np.full(len(rows), np.nan)
    for keys in (["outward", "property_type"], ["district", "property_type"], ["property_type"]):
        g = fit_rows.groupby(keys)["price"].agg(["median", "size"]).reset_index()
        g = g[g["size"] >= (n if len(keys) > 1 else 1)]
        m = rows[keys].merge(g, on=keys, how="left")["median"].to_numpy()
        out = np.where(np.isnan(out), m, out)
    return out


# ---------- evaluation ----------


def _groups(df: pd.DataFrame) -> dict[str, pd.Series]:
    g = {
        "England and Wales": pd.Series(True, index=df.index),
        "South Yorkshire": df["county"].astype(str) == FOCUS_COUNTY,
    }
    for code, label in TYPE_LABELS.items():
        g[f"England and Wales, {label}"] = df["property_type"].astype(str) == code
    return g


def score_table(df: pd.DataFrame, window: str, predictions: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for model, pred in predictions.items():
        for group, mask in _groups(df).items():
            mask = mask.to_numpy() & ~np.isnan(pred)
            if mask.sum():
                rows.append(
                    {
                        "model": model,
                        "window": window,
                        "group": group,
                        **price_errors(df["price"].to_numpy()[mask], pred[mask]),
                    }
                )
    return rows


def range_coverage(df: pd.DataFrame, lo: np.ndarray, hi: np.ndarray, window: str) -> list[dict]:
    rows = []
    for group, mask in _groups(df).items():
        m = mask.to_numpy()
        price = df["price"].to_numpy()[m]
        rows.append(
            {
                "window": window,
                "group": group,
                "n": int(m.sum()),
                "coverage_pct": float(100 * np.mean((price >= lo[m]) & (price <= hi[m]))),
                "median_width_pct": float(100 * np.median((hi[m] - lo[m]) / price)),
            }
        )
    return rows


def abstention_table(X: pd.DataFrame, pred: np.ndarray, window: str) -> list[dict]:
    rows = []
    for k in (0, 5, 10, 20):
        keep = X["n_outward"].to_numpy() >= k
        rows.append(
            {
                "window": window,
                "min_area_sales": k,
                "abstain_pct": float(100 * (1 - keep.mean())),
                **price_errors(X["price"].to_numpy()[keep], pred[keep]),
            }
        )
    return rows


# ---------- pipeline ----------


def run(settings: Settings, log_to_mlflow: bool = True) -> dict[str, pd.DataFrame]:
    con = duckdb.connect(str(settings.warehouse), read_only=True)
    try:
        tr = F.load_rows(con, *settings.windows["train"])
        va = F.load_rows(con, *settings.windows["validation"])
        te = F.load_rows(con, *settings.windows["test"])
    finally:
        con.close()
    n_area = settings.min_area_sales
    scores, coverage, abstain = [], [], []

    # Stage 1: choose on validation.
    lookup = postcode_lookup(tr)
    Xtr = F.encode_out_of_fold(tr)
    va_l = apply_lookup(va, lookup)
    Xva = F.encode(va_l, F.fit_tables(tr))
    point = fit_point(Xtr, tr["y"])
    ridge = fit_ridge(Xtr, tr["y"])
    p_va = np.exp(point.predict(Xva[F.FEATURES]))
    scores += score_table(
        Xva,
        "validation",
        {
            "b1_area_median": area_median_b1(tr, va_l, n_area),
            "ridge": np.exp(predict_ridge(ridge, Xva)),
            "lightgbm": p_va,
        },
    )
    q_lo, q_hi = fit_quantiles(Xtr, tr["y"])
    lo_va, hi_va = np.exp(q_lo.predict(Xva[F.FEATURES])), np.exp(q_hi.predict(Xva[F.FEATURES]))
    coverage += range_coverage(Xva, lo_va, hi_va, "validation")
    abstain += abstention_table(Xva, p_va, "validation")

    # Stage 2: refit on train + validation, report on test.
    fit = pd.concat([tr, va], ignore_index=True)
    lookup = postcode_lookup(fit)
    area = F.fit_tables(fit)
    Xfit = F.encode_out_of_fold(fit)
    te_l = apply_lookup(te, lookup)
    Xte = F.encode(te_l, area)
    point = fit_point(Xfit, fit["y"])
    p_te = np.exp(point.predict(Xte[F.FEATURES]))
    scores += score_table(
        Xte,
        "test",
        {
            "b1_area_median": area_median_b1(fit, te_l, n_area),
            "lightgbm": p_te,
        },
    )
    q_lo, q_hi = fit_quantiles(Xfit, fit["y"])
    lo_te, hi_te = np.exp(q_lo.predict(Xte[F.FEATURES])), np.exp(q_hi.predict(Xte[F.FEATURES]))
    coverage += range_coverage(Xte, lo_te, hi_te, "test")
    abstain += abstention_table(Xte, p_te, "test")
    accepted = Xte["n_outward"].to_numpy() >= n_area
    scores += score_table(Xte[accepted], "test, accepted requests", {"lightgbm": p_te[accepted]})

    results = {
        "model_results": pd.DataFrame(scores),
        "range_coverage": pd.DataFrame(coverage),
        "abstention": pd.DataFrame(abstain),
    }
    out = settings.outputs
    out.mkdir(parents=True, exist_ok=True)
    for name, df in results.items():
        df.round(2).to_csv(out / f"{name}.csv", index=False)

    meta = {
        "model": "LightGBM, L1 loss on log price",
        "fitted_on": [str(fit["sale_date"].min().date()), str(fit["sale_date"].max().date())],
        "fitting_sales": int(len(fit)),
        "features": F.FEATURES,
        "range": list(RANGE),
        "min_area_sales": n_area,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "test_median_abs_pct_error": round(
            float(
                results["model_results"]
                .query("model == 'lightgbm' and window == 'test' and group == 'England and Wales'")[
                    "median_abs_pct_error"
                ]
                .iloc[0]
            ),
            2,
        ),
    }
    bundle = save_bundle(
        settings.root / "models" / "current", point, q_lo, q_hi, area, lookup, meta
    )
    if log_to_mlflow:
        from property_price.tracking import log_model_run

        log_model_run(settings, results, meta, bundle)
    return results


def save_bundle(path: Path, point, q_lo, q_hi, area: F.AreaTables, lookup, meta) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    for name, model in (("point", point), ("q10", q_lo), ("q90", q_hi)):
        model.booster_.save_model(str(path / f"{name}.txt"))
    for name, table in area.tables.items():
        table.to_parquet(path / f"area_{name}.parquet", index=False)
    for name, table in lookup.items():
        table.to_parquet(path / f"lookup_{name}.parquet", index=False)
    meta = {**meta, "global_mean": area.global_mean, "counties": area.counties}
    (path / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path
