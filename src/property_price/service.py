"""HTTP service: price estimate with an 80% range and an explanation, or a reasoned refusal.

Run locally with `python -m property_price serve` and open http://127.0.0.1:8000.

The model bundle is, in order: the version PROPERTY_PRICE_BUNDLE_VERSION fetched from the S3
bucket PROPERTY_PRICE_BUNDLE_BUCKET (deployment), the folder PROPERTY_PRICE_BUNDLE, or the
version named in models/CHAMPION. Each request is logged as one JSON line (outward postcode only,
never the full postcode or price inputs). /metrics serves Prometheus text counters.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from property_price import bundle_store
from property_price.config import REPO_ROOT
from property_price.production import Declined, Predictor, normalise_postcode

STATIC = Path(__file__).parent / "static"
NOTE = (
    "Statistical estimate from HM Land Registry sales, energy certificates and ONS postcode "
    "data. It is not a valuation: the condition and features of the property are not known. "
    "Prices are at the level of the month shown."
)
LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)

log = logging.getLogger("property_price.service")


class EstimateRequest(BaseModel):
    postcode: str = Field(max_length=20, examples=["S10 2TN"])
    property_type: Literal["D", "S", "T", "F"] = Field(
        description="D detached, S semi-detached, T terraced, F flat or maisonette"
    )
    new_build: bool = False
    tenure: Literal["freehold", "leasehold"] = "freehold"
    floor_area: float | None = Field(default=None, gt=10, lt=2000, description="Square metres")
    rooms: int | None = Field(default=None, ge=1, le=49, description="Habitable rooms")
    build_year: int | None = Field(default=None, ge=1600, le=date.today().year)
    energy_rating: Literal["A", "B", "C", "D", "E", "F", "G"] | None = None
    built_form: (
        Literal[
            "Detached",
            "Semi-Detached",
            "End-Terrace",
            "Mid-Terrace",
            "Enclosed End-Terrace",
            "Enclosed Mid-Terrace",
        ]
        | None
    ) = None
    floor_level: int | None = Field(default=None, ge=-1, le=60, description="Flats; 0 = ground")
    previous_price: float | None = Field(default=None, gt=1000, lt=1e8)
    previous_sale_date: date | None = None


class EstimateResponse(BaseModel):
    status: Literal["ok", "declined"]
    estimate: int | None = None
    range_low: int | None = None
    range_high: int | None = None
    explanation: dict[str, float] | None = Field(
        default=None,
        description="Effect of each group of inputs, in % of the price, against the baseline",
    )
    baseline: int | None = None
    sector_sales: int | None = None
    postcode_terminated: bool | None = Field(
        default=None,
        description="True if ONS lists the postcode as no longer in use (estimate for its area)",
    )
    price_level_month: str | None = None
    model_version: str | None = None
    reason: str | None = None
    note: str = NOTE


def _round(v: float) -> int:
    return int(round(v / 1000.0) * 1000)


def champion_bundle(root: Path = REPO_ROOT) -> Path:
    env = os.environ.get("PROPERTY_PRICE_BUNDLE")
    if env:
        return Path(env)
    marker = root / "models" / "CHAMPION"
    if not marker.exists():
        raise FileNotFoundError("no models/CHAMPION file and PROPERTY_PRICE_BUNDLE is not set")
    return root / "models" / marker.read_text(encoding="utf-8").strip()


def resolve_bundle(root: Path = REPO_ROOT) -> tuple[Path, dict[str, float]]:
    """The bundle folder to serve, and the seconds spent fetching it (S3 only)."""
    bucket = os.environ.get("PROPERTY_PRICE_BUNDLE_BUCKET")
    version = os.environ.get("PROPERTY_PRICE_BUNDLE_VERSION")
    if bucket and version:
        dest = Path(os.environ.get("PROPERTY_PRICE_BUNDLE_DIR", "/tmp/bundles"))
        return bundle_store.fetch(bucket, version, dest)
    return champion_bundle(root), {}


class Metrics:
    def __init__(self):
        self.requests = {"ok": 0, "declined": 0, "error": 0}
        self.buckets = [0] * (len(LATENCY_BUCKETS) + 1)
        self.latency_sum = 0.0

    def observe(self, status: str, seconds: float) -> None:
        self.requests[status] += 1
        self.latency_sum += seconds
        for i, edge in enumerate(LATENCY_BUCKETS):
            if seconds <= edge:
                self.buckets[i] += 1
                return
        self.buckets[-1] += 1

    def text(self, version: str) -> str:
        lines = [
            "# HELP estimate_requests_total Estimate requests by outcome.",
            "# TYPE estimate_requests_total counter",
        ]
        for status, n in self.requests.items():
            lines.append(f'estimate_requests_total{{status="{status}"}} {n}')
        lines += [
            "# HELP estimate_latency_seconds Time to answer an estimate request.",
            "# TYPE estimate_latency_seconds histogram",
        ]
        cumulative = 0
        for edge, n in zip(LATENCY_BUCKETS, self.buckets, strict=False):
            cumulative += n
            lines.append(f'estimate_latency_seconds_bucket{{le="{edge}"}} {cumulative}')
        total = sum(self.buckets)
        lines.append(f'estimate_latency_seconds_bucket{{le="+Inf"}} {total}')
        lines.append(f"estimate_latency_seconds_sum {self.latency_sum:.6f}")
        lines.append(f"estimate_latency_seconds_count {total}")
        lines.append(f'model_info{{version="{version}"}} 1')
        return "\n".join(lines) + "\n"


def create_app(bundle: Path | None = None) -> FastAPI:
    app = FastAPI(title="Property Price Estimation Service", version="2.0.0")
    state: dict = {"predictor": None, "error": None}
    metrics = Metrics()
    loading = threading.Lock()  # requests run in a thread pool; load the bundle once

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # The submitted values are not echoed back: they can be very long, and a NaN in the body
        # cannot be written as JSON.
        errors = [{k: v for k, v in e.items() if k != "input"} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})

    def predictor() -> Predictor:
        with loading:
            return _load()

    def _load() -> Predictor:
        if state["predictor"] is None:
            path, seconds = (bundle, {}) if bundle else resolve_bundle()
            p = Predictor(path)
            seconds = {**seconds, **p.load_seconds}
            log.info(
                json.dumps(
                    {
                        "event": "bundle_loaded",
                        "model_version": p.meta["version"],
                        "seconds": seconds,
                        "total_seconds": round(sum(seconds.values()), 3),
                    }
                )
            )
            state["predictor"] = p
        return state["predictor"]

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        p = predictor()
        return {"status": "ready", "model_version": p.meta["version"]}

    @app.post("/events")
    def warm_up():
        """Scheduled warm-up. On Lambda, the web adapter passes non-HTTP events (here the
        EventBridge schedule) to this path; loading the bundle here keeps a visitor's first
        estimate from waiting for it."""
        p = predictor()
        primed = p.prime()
        log.info(
            json.dumps(
                {"event": "warm_up", "model_version": p.meta["version"], "prime_seconds": primed}
            )
        )
        return {"status": "warm", "model_version": p.meta["version"]}

    @app.get("/model-info")
    def model_info():
        m = predictor().meta
        keys = (
            "version",
            "origin",
            "fitting_sales",
            "window_years",
            "model_settings",
            "range_adjustment",
            "trained_utc",
            "headline_backtest",
        )
        return {k: m.get(k) for k in keys}

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus():
        version = state["predictor"].meta["version"] if state["predictor"] else "not loaded"
        return metrics.text(version)

    @app.post("/estimate", response_model=EstimateResponse)
    def estimate(req: EstimateRequest, request: Request):
        model = predictor()  # the first request in an instance loads the bundle (logged apart)
        t0 = time.perf_counter()
        request_id = (request.headers.get("x-request-id") or uuid.uuid4().hex[:12])[:64]
        pc = normalise_postcode(req.postcode)
        outward = pc.split(" ")[0] if pc else None
        steps = None
        try:
            out = model.estimate(req.model_dump())
            steps = out["timings_ms"]
            resp = EstimateResponse(
                status="ok",
                estimate=_round(out["estimate"]),
                range_low=_round(min(out["range_low"], out["estimate"])),
                range_high=_round(max(out["range_high"], out["estimate"])),
                explanation=out["explanation"],
                baseline=_round(out["baseline"]),
                sector_sales=out["sector_sales"],
                postcode_terminated=out["postcode_terminated"],
                price_level_month=out["price_level_month"],
                model_version=out["model_version"],
            )
            status = "ok"
        except Declined as e:
            resp = EstimateResponse(status="declined", reason=str(e))
            status = "declined"
        except Exception:
            metrics.observe("error", time.perf_counter() - t0)
            log.exception(json.dumps({"event": "estimate_error", "request_id": request_id}))
            raise
        seconds = time.perf_counter() - t0
        metrics.observe(status, seconds)
        log.info(
            json.dumps(
                {
                    "event": "estimate",
                    "request_id": request_id,
                    "status": status,
                    "outward": outward,
                    "property_type": req.property_type,
                    "inputs": sorted(
                        k for k, v in req.model_dump().items() if v not in (None, False)
                    ),
                    "latency_ms": round(1000 * seconds, 1),
                    "steps_ms": steps,
                }
            )
        )
        return resp

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "index.html")

    return app


def app_factory() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return create_app()
