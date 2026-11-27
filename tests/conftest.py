"""Hand-written test rows in the published 16-column layout (no header), built to hit each rule."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from property_price.config import load_settings

REPO = Path(__file__).resolve().parents[1]


def row(
    tid,
    price,
    day,
    postcode,
    ptype="T",
    cat="A",
    status="A",
    district="SHEFFIELD",
    county="SOUTH YORKSHIRE",
):
    fields = [
        f"{{{tid}}}",
        str(price),
        f"{day} 00:00",
        postcode,
        ptype,
        "N",
        "F",
        "1",
        "",
        "A STREET",
        "",
        "SHEFFIELD",
        district,
        county,
        cat,
        status,
    ]
    return ",".join(f'"{f}"' for f in fields)


@pytest.fixture
def project(tmp_path: Path):
    shutil.copytree(REPO / "config", tmp_path / "config")
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    files = {
        2023: [
            row("A1", 100000, "2023-03-01", "S10 1AA"),
            row("A2", 120000, "2023-04-01", "S10 2BB"),
            row("A3", 110000, "2023-05-01", "S10 3CC"),
            row("A4", 130000, "2023-06-01", "S10 4DD"),
            row("A5", 90000, "2023-07-01", "S10 5EE"),
            row("A6", 400000, "2023-08-01", "S11 1AA", ptype="D"),
            row("X1", 250000, "2023-08-02", "S10 1AA", cat="B"),
            row("X2", 50000, "2023-08-03", "S10 1AA", ptype="O"),
            row("X3", 80000, "2023-08-04", ""),
            row("X4", 1, "2023-08-05", "S10 1AA"),
        ],
        2024: [row("A7", 105000, "2024-02-01", "S11 2BB", ptype="D")],
        2025: [
            row("V1", 115000, "2025-02-01", "S10 9ZZ"),
            row("V2", 500000, "2025-03-01", "S11 9ZZ", ptype="D"),
            row("V3", 200000, "2025-04-01", "S99 9ZZ", ptype="F"),
            row("T1", 125000, "2025-08-01", "S10 8ZZ"),
        ],
        2026: [row("F1", 140000, "2026-02-01", "S10 7ZZ")],
    }
    all_rows = [r for rows in files.values() for r in rows]
    (raw / "pp-complete.csv").write_text("\n".join(all_rows) + "\n", encoding="utf-8")
    return load_settings(tmp_path)
