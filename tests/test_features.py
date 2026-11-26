import numpy as np
import pandas as pd
import pytest

from property_price import features as F


def _rows():
    return pd.DataFrame(
        {
            "transaction_id": ["a", "b", "c", "d"],
            "price": [100_000, 200_000, 300_000, 400_000],
            "property_type": ["T", "T", "T", "D"],
            "district": ["X"] * 4,
            "county": ["C"] * 4,
            "outward": ["S10", "S10", "S11", "S10"],
            "sector": ["S10 1", "S10 1", "S11 1", "S10 2"],
            "new_build": 0,
            "leasehold": 0,
            "month_of_year": 1,
            "fold": [0, 1, 2, 3],
        }
    ).assign(y=lambda d: np.log(d["price"]))


def test_out_of_fold_levels_exclude_the_row_itself():
    X = F.encode_out_of_fold(_rows())
    # Row a's sector S10 1 (terraced) then holds only row b, so its count is 1, not 2.
    assert np.expm1(X.loc[0, "log_n_sector"]) == pytest.approx(1)
    # Row c is alone in S11: no own-area sales remain, so it leans on the wider area.
    assert X.loc[2, "log_n_outward"] == 0


def test_scoring_uses_full_window_tables_and_shrinks_small_areas():
    rows = _rows()
    area = F.fit_tables(rows)
    X = F.encode(rows.iloc[[0]], area)
    assert np.expm1(X.loc[0, "log_n_sector"]) == pytest.approx(2)
    raw_mean = np.log([100_000, 200_000]).mean()
    assert X.loc[0, "enc_sector"] != raw_mean  # pulled towards the outward level


def test_unseen_area_falls_back_to_wider_levels():
    area = F.fit_tables(_rows())
    new = _rows().iloc[[0]].assign(outward="ZZ9", sector="ZZ9 9")
    X = F.encode(new, area)
    assert X.loc[0, "log_n_outward"] == 0
    assert X.loc[0, "enc_outward"] == X.loc[0, "enc_district"]
