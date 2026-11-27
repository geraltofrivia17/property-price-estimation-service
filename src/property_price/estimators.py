"""Models fitted on one backtest frame. Every model predicts the real log price; the price
estimate is exp(prediction + index_now).

- b1: median real log price by outward postcode and type (at least `min_area_sales` sales),
  then district and type, then type. The index-adjusted version of the v1 B1 baseline.
- ridge: linear model on the same features (numeric imputed with the fitting median plus a
  missing flag, categorical one-hot), fitted on a fixed random subset of rows.
- lightgbm: gradient-boosted trees with an absolute-error objective.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from property_price.dataset import CATEGORICAL, Frame

MODELS = ("b1", "ridge", "lightgbm")
SEED = 20261127


@dataclass
class AreaMedian:
    min_sales: int

    def fit(self, rows: pd.DataFrame, target: pd.Series) -> AreaMedian:
        d = rows[["outward", "district", "property_type"]].assign(y=target.to_numpy())
        self.levels = []
        for keys in (["outward", "property_type"], ["district", "property_type"]):
            g = d.groupby(keys, observed=True)["y"].agg(["median", "size"])
            self.levels.append((keys, g.loc[g["size"] >= self.min_sales, "median"]))
        self.by_type = d.groupby("property_type", observed=True)["y"].median()
        self.overall = float(d["y"].median())
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        out = np.full(len(rows), np.nan)
        for keys, med in self.levels:
            idx = pd.MultiIndex.from_frame(rows[keys].astype(object))
            v = med.reindex(idx).to_numpy()
            out = np.where(np.isnan(out), v, out)
        v = self.by_type.reindex(rows["property_type"].astype(object)).to_numpy()
        out = np.where(np.isnan(out), v, out)
        return np.where(np.isnan(out), self.overall, out)


def _ridge(features: list[str]):
    numeric = [f for f in features if f not in CATEGORICAL]
    cats = [f for f in features if f in CATEGORICAL]
    prep = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                numeric,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), cats),
        ]
    )
    return make_pipeline(prep, Ridge(alpha=1.0))


def fit_predict(
    frame: Frame, params: dict, min_area_sales: int, ridge_max_rows: int, n_jobs: int = -1
) -> tuple[dict[str, np.ndarray], lgb.LGBMRegressor]:
    """Fit every model on the frame's fitting rows. Returns real log predictions for the
    scored rows, by model, and the fitted LightGBM model."""
    fit, score, features = frame.fit, frame.score, frame.features
    y = fit["real_y"]
    preds = {"b1": AreaMedian(min_area_sales).fit(fit, y).predict(score)}

    rng = np.random.default_rng(SEED)
    take = np.sort(rng.choice(len(fit), size=min(len(fit), ridge_max_rows), replace=False))
    ridge = _ridge(features)
    sub = fit.iloc[take]
    cat_as_str = {c: sub[c].astype(str) for c in CATEGORICAL}
    ridge.fit(sub[features].assign(**cat_as_str), y.iloc[take])
    preds["ridge"] = ridge.predict(
        score[features].assign(**{c: score[c].astype(str) for c in CATEGORICAL})
    )

    gbm = lgb.LGBMRegressor(**params, random_state=SEED, n_jobs=n_jobs, verbose=-1)
    gbm.fit(fit[features], y)
    preds["lightgbm"] = gbm.predict(score[features])
    return preds, gbm
