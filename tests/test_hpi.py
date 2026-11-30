"""The repeat-sales index recovers a known index from simulated repeat sales."""

from datetime import date

import numpy as np
import pandas as pd

from property_price import hpi


def _simulated(n_props=6000, months=60, seed=1):
    rng = np.random.default_rng(seed)
    true = np.cumsum(rng.normal(0.004, 0.01, months))
    true -= true[0]
    rows = []
    for p in range(n_props):
        level = rng.normal(12, 0.5)
        sale_months = np.sort(rng.choice(months, size=rng.integers(2, 4), replace=False))
        for i, m in enumerate(sale_months):
            price = np.exp(level + true[m] + rng.normal(0, 0.05))
            d = date(1995 + m // 12, m % 12 + 1, 15)
            rows.append((f"p{p}", d, price, "Y" if i == 0 and p % 50 == 0 else "N", "R1"))
    df = pd.DataFrame(rows, columns=["property_id", "sale_date", "price", "old_new", "region_key"])
    return df, true


def test_index_recovers_simulated_index():
    sales, true = _simulated()
    pairs = hpi.repeat_pairs(sales)
    idx = hpi.fit_index(pairs, cutoff=date(2000, 1, 1)).set_index("month")["log_index"]
    err = np.abs(idx.to_numpy() - true[: len(idx)])
    assert err.max() < 0.02  # within 2% everywhere


def test_cutoff_excludes_later_pairs_and_lookup_holds_last_value():
    sales, _ = _simulated(n_props=2000)
    pairs = hpi.repeat_pairs(sales)
    table = hpi.fit_index(pairs, cutoff=date(1998, 1, 1))
    assert table["month"].max() == 35  # December 1997
    index = hpi.Index(table)
    v = index.value(["R1", "R1"], [35, 50])
    assert v[0] == v[1]  # months after the cut-off use the last estimated month


def test_lookup_falls_back_to_the_national_mean_for_a_missing_region_month():
    table = pd.DataFrame(
        {"region_key": ["A", "A", "B"], "month": [0, 1, 0], "log_index": [0.0, 0.1, 0.3]}
    )
    v = hpi.Index(table).value(["A", "B", "Z"], [1, 1, 0])
    np.testing.assert_allclose(v, [0.1, 0.1, 0.15])  # B has no month 1; Z is unknown


def test_short_gaps_new_build_firsts_and_extremes_are_dropped():
    sales = pd.DataFrame(
        {
            "property_id": ["a", "a", "b", "b", "c", "c"],
            "sale_date": [
                date(2000, 1, 1),
                date(2000, 3, 1),
                date(2000, 1, 1),
                date(2002, 1, 1),
                date(2000, 1, 1),
                date(2001, 1, 1),
            ],
            "price": [100_000, 110_000, 100_000, 120_000, 100_000, 400_000],
            "old_new": ["N", "N", "Y", "N", "N", "N"],
            "region_key": "R1",
        }
    )
    assert hpi.repeat_pairs(sales).empty


def test_official_comparison_matches_identical_series(tmp_path):
    from property_price import ukhpi

    months = np.arange(0, 48)
    level = 0.004 * months + 0.02 * np.sin(months / 5)
    rows = []
    for code in ("E12000003", "W92000004", "S92000003"):
        for m, v in zip(months, level, strict=True):
            d = date(1995 + m // 12, m % 12 + 1, 1)
            rows.append(
                {
                    "Date": d.strftime("%d/%m/%Y"),
                    "RegionName": "x",
                    "AreaCode": code,
                    "Index": 100 * np.exp(v),
                }
            )
    path = tmp_path / "full.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    official = ukhpi.load_official(path)
    assert set(official["region_key"]) == {"E12000003", "Wales"}  # Scotland dropped
    ours = official.rename(columns={"official": "log_index"})
    summary, _ = ukhpi.compare(ours, official)
    assert (summary["corr_12m_change"] > 0.9999).all()
    assert (summary["mean_abs_diff_12m_change_pts"] < 1e-9).all()
    assert summary.loc[0, "first_month"] == "1995-01" and summary.loc[0, "months"] == 48
