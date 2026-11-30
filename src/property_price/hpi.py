"""Repeat-sales house price index by region and month.

For each property sold more than once, the change in log price between consecutive sales is
explained by the change in a monthly index (Bailey, Muth and Nourse). Two refinements:
- Case-Shiller style weighting: pairs further apart in time are noisier, so the second stage
  weights each pair by the inverse of its expected squared error given the gap.
- A small smoothness penalty between neighbouring months, so thin recent months do not jump.

Pairs are dropped when the sales are under six months apart (likely refurbishment or a
non-market transfer), when the first sale is a new build (new-build premium), or when the
implied change is extreme. Each index is estimated only from pairs whose later sale is before
the cut-off, so it can be used in a backtest without seeing the future.

Regions: the nine English regions and Wales, from the postcode's ONS region and country.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsqr

START = date(1995, 1, 1)
MIN_GAP_MONTHS = 6
MAX_ANNUAL_LOG_CHANGE = 0.5
SMOOTHING = 20.0


def month_number(d) -> np.ndarray:
    """Months since January 1995 (0 = Jan 1995)."""
    d = pd.to_datetime(pd.Series(d))
    return ((d.dt.year - START.year) * 12 + d.dt.month - 1).to_numpy()


def region_key(country, region) -> np.ndarray:
    country = pd.Series(country, dtype="object")
    region = pd.Series(region, dtype="object")
    return np.where(country == "W92000004", "Wales", region.fillna("unknown")).astype(object)


def repeat_pairs(sales: pd.DataFrame) -> pd.DataFrame:
    """Consecutive sales of the same property, with the filters above applied.

    `sales` needs an id column (`pid` or `property_id`), sale_date, price, old_new, region_key.
    """
    key = "pid" if "pid" in sales.columns else "property_id"
    s = sales[[key, "sale_date", "price", "old_new", "region_key"]].copy()
    s["m"] = month_number(s["sale_date"])
    s = s.sort_values([key, "sale_date"])
    prev = s.groupby(key, observed=True).shift(1)
    pairs = pd.DataFrame(
        {
            "region_key": s["region_key"].to_numpy(),
            "m1": prev["m"].to_numpy(),
            "m2": s["m"].to_numpy(),
            "dy": np.log(s["price"].to_numpy()) - np.log(prev["price"].to_numpy()),
            "first_new": prev["old_new"].to_numpy() == "Y",
        }
    ).dropna(subset=["m1"])
    pairs["m1"] = pairs["m1"].astype(int)
    gap = pairs["m2"] - pairs["m1"]
    annual = (pairs["dy"] / (gap / 12).clip(lower=0.5)).abs()
    keep = (gap >= MIN_GAP_MONTHS) & ~pairs["first_new"] & (annual <= MAX_ANNUAL_LOG_CHANGE)
    return pairs.loc[keep, ["region_key", "m1", "m2", "dy"]].reset_index(drop=True)


def _solve(m1, m2, dy, n_months, weights=None):
    n = len(dy)
    w = np.ones(n) if weights is None else np.sqrt(weights)
    rows = np.repeat(np.arange(n), 2)
    cols = np.column_stack([m2, m1]).ravel()
    vals = np.column_stack([w, -w]).ravel()
    keep = cols > 0  # month 0 is the base (index 0)
    a = sparse.csr_matrix((vals[keep], (rows[keep], cols[keep] - 1)), shape=(n, n_months - 1))
    # Smoothness rows: sqrt(lambda) * (b_t - b_{t-1}) = 0
    k = np.arange(1, n_months)
    s_rows = np.repeat(np.arange(n_months - 1), 2)
    s_cols = np.column_stack([k, k - 1]).ravel()
    s_vals = np.tile([1.0, -1.0], n_months - 1) * np.sqrt(SMOOTHING)
    sk = s_cols > 0
    smooth = sparse.csr_matrix(
        (s_vals[sk], (s_rows[sk], s_cols[sk] - 1)), shape=(n_months - 1, n_months - 1)
    )
    design = sparse.vstack([a, smooth]).tocsr()
    target = np.concatenate([dy * w, np.zeros(n_months - 1)])
    beta = lsqr(design, target, atol=1e-10, btol=1e-10, iter_lim=20000)[0]
    return np.concatenate([[0.0], beta])


def fit_index(pairs: pd.DataFrame, cutoff: date) -> pd.DataFrame:
    """Monthly log index per region from pairs whose later sale is before `cutoff`."""
    last = int(month_number([cutoff])[0]) - 1  # last complete month before the cut-off
    usable = pairs[pairs["m2"] <= last]
    out = []
    for region, p in usable.groupby("region_key", observed=True):
        n_months = last + 1
        m1, m2, dy = p["m1"].to_numpy(), p["m2"].to_numpy(), p["dy"].to_numpy()
        beta = _solve(m1, m2, dy, n_months)
        # Second stage: weight pairs by inverse expected squared error given the gap.
        resid2 = (dy - (beta[m2] - beta[m1])) ** 2
        gap = (m2 - m1).astype(float)
        coef = np.polyfit(gap, resid2, 1)
        expected = np.clip(np.polyval(coef, gap), resid2.mean() * 0.1, None)
        beta = _solve(m1, m2, dy, n_months, weights=1.0 / expected)
        out.append(
            pd.DataFrame(
                {
                    "region_key": region,
                    "month": np.arange(n_months),
                    "log_index": beta,
                    "pairs": len(p),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


@dataclass
class Index:
    """Look up the log index for a region and month; months after the cut-off use the last
    estimated month (no forecast of future price changes)."""

    table: pd.DataFrame

    def __post_init__(self):
        self.last_month = int(self.table["month"].max())
        self._lookup = self.table.set_index(["region_key", "month"])["log_index"]
        nat = self.table.groupby("month")["log_index"].mean()
        self._national = nat

    def value(self, region_key, months) -> np.ndarray:
        months = np.minimum(np.asarray(months), self.last_month)
        idx = pd.MultiIndex.from_arrays([np.asarray(region_key, dtype=object), months])
        v = self._lookup.reindex(idx).to_numpy(dtype=float, copy=True)
        missing = np.isnan(v)
        if missing.any():
            v[missing] = self._national.reindex(months[missing]).to_numpy()
        return v
