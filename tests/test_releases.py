"""Comparing two dated Price Paid releases: changes and completeness by age."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from property_price import releases


def _write(folder: Path, rows: list[list[str]]) -> None:
    folder.mkdir(parents=True)
    with open(folder / "pp-2026.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def _row(tid, price, day, old_new="N", category="A", ptype="T", town="SHEFFIELD"):
    return [
        tid,
        str(price),
        f"{day} 00:00",
        "S1 1AA",
        ptype,
        old_new,
        "F",
        "1",
        "",
        "ROAD",
        "",
        town,
        "SHEFFIELD",
        "SOUTH YORKSHIRE",
        category,
        "A",
    ]


def test_changes_and_completeness(tmp_path: Path):
    old = [
        _row("a", 100000, "2026-01-10"),
        _row("b", 200000, "2026-02-10"),
        _row("c", 300000, "2026-02-11"),
        _row("d", 150000, "2026-01-05"),  # deleted later
    ]
    new = [
        _row("a", 100000, "2026-01-10"),
        _row("b", 210000, "2026-02-10"),  # price corrected
        _row("c", 300000, "2026-02-11", town="ROTHERHAM"),  # address changed
        _row("e", 250000, "2026-02-20"),  # published late
        _row("f", 260000, "2026-03-02"),  # first release of March
        _row("g", 400000, "2026-01-15", old_new="Y"),  # late new build
        _row("h", 90000, "2026-03-03", category="B"),  # not counted in completeness
    ]
    _write(tmp_path / "2026-03-01", old)
    _write(tmp_path / "2026-04-01", new)
    out = releases.compare(tmp_path / "2026-03-01", tmp_path / "2026-04-01")
    s = out["summary"].iloc[0]
    assert (s["added"], s["removed"], s["changed"]) == (4, 1, 2)
    assert (s["old_latest_month"], s["new_latest_month"]) == ("2026-02", "2026-03")
    assert set(out["fields"]["field"]) == {"price", "town"}
    c = out["completeness"]
    feb = c[(c["group"] == "existing") & (c["age_old"] == 0)].iloc[0]
    assert (feb["old_count"], feb["new_count"]) == (2, 3)
    assert abs(feb["ratio"] - 2 / 3) < 1e-9
    # January lost a deleted sale, so the earlier release held more than the later one.
    assert c.loc[(c["group"] == "existing") & (c["age_old"] == 1), "ratio"].iloc[0] == 2


def test_profile_caps_and_fills():
    table = pd.DataFrame(
        {
            "group": ["existing", "existing", "new_build", "new_build"],
            "age_old": [0, 1, 0, 1],
            "age_new": [1, 2, 1, 2],
            "ratio": [0.5, 1.2, 0.9, 0.9],
            "share": [float("nan"), float("nan"), 0.1, 1.3],
        }
    )
    p = releases.profile(table, max_age=4)
    e = p[p["group"] == "existing"].set_index("age")["published"]
    n = p[p["group"] == "new_build"].set_index("age")["published"]
    assert list(e) == [0.5, 1.0, 1.0, 1.0, 1.0]
    # Ages missing from the table count as fully published; shares above 1 are capped.
    assert list(n) == [1.0, 0.1, 1.0, 1.0, 1.0]


def test_month_index():
    assert releases.month_index("2026-01") - releases.month_index("2025-12") == 1
