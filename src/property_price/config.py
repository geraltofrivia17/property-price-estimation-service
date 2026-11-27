"""Settings from config/settings.toml, with paths resolved against the repository root.

PROPERTY_PRICE_ROOT overrides the root (used inside the container).
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

REPO_ROOT = Path(os.environ.get("PROPERTY_PRICE_ROOT", Path(__file__).resolve().parents[2]))

WINDOW_NAMES = ("train", "validation", "test", "final")


@dataclass(frozen=True)
class BacktestSettings:
    window_years: int
    horizon_months: int
    step_months: int
    tuning: tuple[date, date]
    headline: tuple[date, date]
    final: date
    experiment: str
    ridge_max_rows: int


@dataclass(frozen=True)
class Settings:
    root: Path
    base_url: str
    files: tuple[str, ...]
    raw_dir: Path
    warehouse: Path
    ppd_category: str
    property_types: tuple[str, ...]
    min_price: int
    windows: dict[str, tuple[date, date]]
    min_area_sales: int
    tracking_uri: str
    experiment: str
    backtest: BacktestSettings
    model_params: dict
    model_source: str
    ukhpi_url: str

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"


def load_settings(root: Path | None = None) -> Settings:
    root = Path(root) if root else REPO_ROOT
    with open(root / "config" / "settings.toml", "rb") as f:
        cfg = tomllib.load(f)
    windows = {
        name: tuple(date.fromisoformat(d) for d in cfg["windows"][name]) for name in WINDOW_NAMES
    }
    validate_windows(windows)
    uri = cfg["tracking"]["uri"]
    if uri.startswith("sqlite:///") and not Path(uri.removeprefix("sqlite:///")).is_absolute():
        uri = "sqlite:///" + (root / uri.removeprefix("sqlite:///")).as_posix()
    return Settings(
        root=root,
        base_url=cfg["data"]["base_url"].rstrip("/"),
        files=tuple(cfg["data"]["files"]),
        raw_dir=root / cfg["data"]["raw_dir"],
        warehouse=root / cfg["data"]["warehouse"],
        ppd_category=cfg["eligibility"]["ppd_category"],
        property_types=tuple(cfg["eligibility"]["property_types"]),
        min_price=int(cfg["eligibility"]["min_price"]),
        windows=windows,
        min_area_sales=int(cfg["baselines"]["min_area_sales"]),
        tracking_uri=uri,
        experiment=cfg["tracking"]["experiment"],
        backtest=_backtest(cfg["backtest"]),
        **_model_params(root, cfg["model"]),
        ukhpi_url=cfg["ukhpi"]["url"],
    )


TUNED_FILE = "model_tuned.toml"


def _model_params(root: Path, defaults: dict) -> dict:
    """LightGBM settings: config/model_tuned.toml (written by the tuning step) overrides the
    defaults in settings.toml when it exists."""
    params, source = dict(defaults), "default"
    tuned = root / "config" / TUNED_FILE
    if tuned.exists():
        with open(tuned, "rb") as f:
            params.update(tomllib.load(f)["model"])
        source = "tuned"
    return {"model_params": params, "model_source": source}


def _backtest(b: dict) -> BacktestSettings:
    tuning = tuple(date.fromisoformat(d) for d in b["tuning"])
    headline = tuple(date.fromisoformat(d) for d in b["headline"])
    final = date.fromisoformat(b["final"])
    for d in (*tuning, *headline, final):
        if d.day != 1:
            raise ValueError("backtest origins must be the first day of a month")
    if not tuning[0] <= tuning[1] < headline[0] <= headline[1] < final:
        raise ValueError("tuning origins must come before headline origins, then the final one")
    return BacktestSettings(
        window_years=int(b["window_years"]),
        horizon_months=int(b["horizon_months"]),
        step_months=int(b["step_months"]),
        tuning=tuning,
        headline=headline,
        final=final,
        experiment=b["experiment"],
        ridge_max_rows=int(b["ridge_max_rows"]),
    )


def validate_windows(windows: dict[str, tuple[date, date]]) -> None:
    """Windows must each run forwards and follow one another without overlap."""
    previous_end = None
    for name in WINDOW_NAMES:
        start, end = windows[name]
        if start > end:
            raise ValueError(f"window {name} ends before it starts")
        if previous_end is not None and start <= previous_end:
            raise ValueError(f"window {name} overlaps the window before it")
        previous_end = end
