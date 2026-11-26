"""HTTP service: price estimate, 80% range, or a reasoned refusal.

Run locally with `python -m property_price serve` and open http://127.0.0.1:8000.
"""

from __future__ import annotations

import json
import os
import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from property_price import features as F
from property_price.config import REPO_ROOT
from property_price.models import apply_lookup

POSTCODE = re.compile(r"^([A-Z]{1,2}[0-9][A-Z0-9]?) ?([0-9][A-Z]{2})$")
STATIC = Path(__file__).parent / "static"
NOTE = (
    "Estimate from HM Land Registry sales of similar properties in the same postcode area. "
    "Not a valuation: size, condition and features of the property are not known."
)


class Request(BaseModel):
    postcode: str = Field(examples=["S10 2TN"])
    property_type: Literal["D", "S", "T", "F"] = Field(
        description="D detached, S semi-detached, T terraced, F flat"
    )
    new_build: bool = False
    tenure: Literal["freehold", "leasehold"] = "freehold"
    month: int | None = Field(default=None, ge=1, le=12, description="Month of sale; default now")

    @field_validator("postcode")
    @classmethod
    def normalise(cls, v: str) -> str:
        v = re.sub(r"\s+", "", v.upper())
        m = POSTCODE.match(v)
        if not m:
            raise ValueError("not a valid UK postcode")
        return f"{m.group(1)} {m.group(2)}"


class Response(BaseModel):
    status: Literal["ok", "declined"]
    estimate: int | None = None
    range_low: int | None = None
    range_high: int | None = None
    reason: str | None = None
    area_sales: int | None = None
    note: str = NOTE


class Bundle:
    def __init__(self, path: Path):
        self.path = path
        self.meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        self.models = {
            n: lgb.Booster(model_file=str(path / f"{n}.txt")) for n in ("point", "q10", "q90")
        }
        self.area = F.AreaTables(
            tables={n: pd.read_parquet(path / f"area_{n}.parquet") for n in F.LEVELS},
            global_mean=self.meta["global_mean"],
            counties=self.meta["counties"],
        )
        self.lookup = {
            k: pd.read_parquet(path / f"lookup_{k}.parquet") for k in ("sector", "outward")
        }
        self.known_outward = set(self.lookup["outward"]["outward"])

    def estimate(self, req: Request) -> Response:
        outward, inward = req.postcode.split(" ")
        if outward not in self.known_outward:
            return Response(
                status="declined",
                reason=f"No sales in postcode area {outward} in the fitting data "
                "(England and Wales only).",
            )
        row = pd.DataFrame(
            [
                {
                    "price": np.nan,
                    "y": np.nan,
                    "property_type": req.property_type,
                    "outward": outward,
                    "sector": f"{outward} {inward[0]}",
                    "new_build": int(req.new_build),
                    "leasehold": int(req.tenure == "leasehold"),
                    "month_of_year": req.month or date.today().month,
                }
            ]
        )
        X = F.encode(apply_lookup(row, self.lookup), self.area)
        n_area = int(X["n_outward"].iloc[0])
        if n_area < self.meta["min_area_sales"]:
            return Response(
                status="declined",
                area_sales=n_area,
                reason=f"Only {n_area} sales of this property type in {outward}; "
                f"at least {self.meta['min_area_sales']} are needed.",
            )
        point, lo, hi = (
            float(np.exp(self.models[n].predict(X[F.FEATURES])[0])) for n in ("point", "q10", "q90")
        )
        lo, hi = min(lo, point), max(hi, point)
        return Response(
            status="ok",
            estimate=_round(point),
            range_low=_round(lo),
            range_high=_round(hi),
            area_sales=n_area,
        )


def _round(v: float) -> int:
    return int(round(v / 1000.0) * 1000)


@lru_cache(maxsize=1)
def load_bundle(path: str) -> Bundle:
    return Bundle(Path(path))


def create_app(bundle_path: Path | None = None) -> FastAPI:
    path = Path(
        bundle_path or os.environ.get("PROPERTY_PRICE_MODEL", REPO_ROOT / "models" / "current")
    )
    app = FastAPI(title="Property Price Estimation Service", version="0.2.0")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/model-info")
    def model_info():
        meta = load_bundle(str(path)).meta
        keys = (
            "model",
            "fitted_on",
            "fitting_sales",
            "range",
            "min_area_sales",
            "test_median_abs_pct_error",
            "created_utc",
        )
        return {k: meta[k] for k in keys}

    @app.post("/estimate", response_model=Response)
    def estimate(req: Request):
        return load_bundle(str(path)).estimate(req)

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
