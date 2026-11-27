"""Out-of-fold area price levels along chains of nested areas.

A chain is a list of area levels from wide to narrow, for example district, outward postcode,
sector, LSOA. At each level the mean target of the area's sales is shrunk towards the level
above it (weight `SHRINK` sales), so a small area leans on its wider area.

Rows used to fit a model get out-of-fold levels: the row's own fold is removed from every sum,
so a sale never contributes to its own level. Rows being scored use full-window tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SHRINK = 5.0


@dataclass(frozen=True)
class Chain:
    name: str
    levels: tuple[str, ...]
    by: tuple[str, ...] = ()  # extra keys at every level, e.g. property type


@dataclass
class Tables:
    chain: Chain
    target: str
    prior: pd.DataFrame | float
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)


def _keys(chain: Chain, level: str) -> list[str]:
    return [level, *chain.by]


def fit(rows: pd.DataFrame, chain: Chain, target: str) -> Tables:
    d = rows[rows[target].notna()]
    if chain.by:
        prior = d.groupby(list(chain.by))[target].mean().rename("prior").reset_index()
    else:
        prior = float(d[target].mean())
    out = Tables(chain, target, prior)
    for level in chain.levels:
        keys = _keys(chain, level)
        out.tables[level] = d.groupby(keys)[target].agg(s="sum", n="size").reset_index()
    return out


def _prior_values(rows: pd.DataFrame, t: Tables) -> np.ndarray:
    if isinstance(t.prior, float):
        return np.full(len(rows), t.prior)
    merged = rows[list(t.chain.by)].merge(t.prior, on=list(t.chain.by), how="left")
    return merged["prior"].fillna(merged["prior"].mean()).to_numpy()


def _combine(rows, t: Tables, sums) -> pd.DataFrame:
    out = {}
    level_value = _prior_values(rows, t)
    for level in t.chain.levels:
        s, n = sums[level]
        level_value = (s + SHRINK * level_value) / (n + SHRINK)
        out[f"lvl_{t.chain.name}_{level}"] = level_value
        out[f"n_{t.chain.name}_{level}"] = np.log1p(n)
    return pd.DataFrame(out, index=rows.index)


def encode(rows: pd.DataFrame, t: Tables) -> pd.DataFrame:
    sums = {}
    for level in t.chain.levels:
        keys = _keys(t.chain, level)
        m = rows[keys].merge(t.tables[level], on=keys, how="left")
        sums[level] = (m["s"].fillna(0).to_numpy(), m["n"].fillna(0).to_numpy())
    return _combine(rows, t, sums)


def encode_out_of_fold(rows: pd.DataFrame, chain: Chain, target: str, fold: str = "fold"):
    """Levels for fitting rows; also returns the full-window tables for scoring."""
    t = fit(rows, chain, target)
    d = rows[rows[target].notna()]
    sums = {}
    for level in chain.levels:
        keys = _keys(chain, level)
        per_fold = d.groupby(keys + [fold])[target].agg(fs="sum", fn="size").reset_index()
        tot = rows[keys + [fold]].merge(t.tables[level], on=keys, how="left")
        own = rows[keys + [fold]].merge(per_fold, on=keys + [fold], how="left")
        s = tot["s"].fillna(0).to_numpy() - own["fs"].fillna(0).to_numpy()
        n = tot["n"].fillna(0).to_numpy() - own["fn"].fillna(0).to_numpy()
        sums[level] = (s, n)
    return _combine(rows, t, sums), t
