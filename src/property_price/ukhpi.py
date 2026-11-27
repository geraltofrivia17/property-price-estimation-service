"""Check our repeat-sales index against the official UK House Price Index.

The official index (ONS and HM Land Registry) is mix-adjusted with a hedonic model and is revised
after publication, so the two are not expected to match exactly. The check is that both tell the
same story by region: 12-month changes compared month by month, and the change over the whole
common period.

Writes outputs/hpi_comparison.csv (by region) and outputs/hpi_comparison_monthly.csv.
"""

from __future__ import annotations

import shutil
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from property_price import dataset, hpi
from property_price.config import Settings
from property_price.download import sha256_of

REGION_NAMES = {
    "E12000001": "North East",
    "E12000002": "North West",
    "E12000003": "Yorkshire and The Humber",
    "E12000004": "East Midlands",
    "E12000005": "West Midlands",
    "E12000006": "East of England",
    "E12000007": "London",
    "E12000008": "South East",
    "E12000009": "South West",
    "Wales": "Wales",
}


def download(settings: Settings) -> Path:
    target = settings.raw_dir / "ukhpi" / "UK-HPI-full-file.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    with (
        urllib.request.urlopen(settings.ukhpi_url, timeout=300) as response,
        open(partial, "wb") as out,
    ):
        shutil.copyfileobj(response, out, 1 << 20)
    partial.replace(target)
    print(f"downloaded {target.name}: {target.stat().st_size} bytes, sha256 {sha256_of(target)}")
    return target


def load_official(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["Date", "AreaCode", "Index"])
    df["date"] = pd.to_datetime(df["Date"], dayfirst=True)
    code = df["AreaCode"].astype(str)
    df["region_key"] = np.where(code == "W92000004", "Wales", code)
    df = df[df["region_key"].isin(REGION_NAMES) & df["Index"].notna()]
    if df.empty:
        raise ValueError("no English region or Wales rows found in the official file")
    df["month"] = hpi.month_number(df["date"])
    df["official"] = np.log(df["Index"].astype(float))
    return df[["region_key", "month", "official"]]


def compare(ours: pd.DataFrame, official: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`ours`: region_key, month, log_index. Both are log levels; compared as changes."""
    m = ours.merge(official, on=["region_key", "month"], how="inner").sort_values(
        ["region_key", "month"]
    )
    g = m.groupby("region_key")
    m["ours_12m"] = 100 * (np.exp(g["log_index"].diff(12)) - 1)
    m["official_12m"] = 100 * (np.exp(g["official"].diff(12)) - 1)
    rows = []
    for region, p in m.groupby("region_key"):
        both = p.dropna(subset=["ours_12m", "official_12m"])
        first, last = p.iloc[0], p.iloc[-1]
        rows.append(
            {
                "region": REGION_NAMES[region],
                "first_month": _label(int(first["month"])),
                "last_month": _label(int(last["month"])),
                "months": len(p),
                "corr_12m_change": float(np.corrcoef(both["ours_12m"], both["official_12m"])[0, 1]),
                "mean_abs_diff_12m_change_pts": float(
                    np.mean(np.abs(both["ours_12m"] - both["official_12m"]))
                ),
                "total_change_ours_pct": float(
                    100 * (np.exp(last["log_index"] - first["log_index"]) - 1)
                ),
                "total_change_official_pct": float(
                    100 * (np.exp(last["official"] - first["official"]) - 1)
                ),
            }
        )
    return pd.DataFrame(rows), m


def _label(month: int) -> str:
    return f"{1995 + month // 12}-{month % 12 + 1:02d}"


def run(settings: Settings, base_path: Path | None = None, download_file: bool = True):
    path = (
        download(settings) if download_file else settings.raw_dir / "ukhpi" / "UK-HPI-full-file.csv"
    )
    official = load_official(path)
    base = str(base_path or settings.warehouse.parent / "model_base.parquet")
    pairs = hpi.repeat_pairs(dataset.load_history(base))
    last = int(official["month"].max())
    cutoff = date(1995 + (last + 1) // 12, (last + 1) % 12 + 1, 1)
    ours = hpi.fit_index(pairs, cutoff=cutoff)
    summary, monthly = compare(ours, official)
    settings.outputs.mkdir(parents=True, exist_ok=True)
    summary.round(3).to_csv(settings.outputs / "hpi_comparison.csv", index=False)
    monthly.round(5).to_csv(settings.outputs / "hpi_comparison_monthly.csv", index=False)
    return summary
