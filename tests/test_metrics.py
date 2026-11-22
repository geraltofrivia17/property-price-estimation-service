import pytest

from property_price.metrics import price_errors


def test_known_values():
    m = price_errors([100, 200, 400], [110, 160, 400])
    assert m["mae"] == pytest.approx(50 / 3)
    assert m["median_abs_pct_error"] == pytest.approx(10.0)
    assert m["within_10_pct"] == pytest.approx(200 / 3)
    assert m["within_20_pct"] == pytest.approx(100.0)
    assert m["median_signed_pct_error"] == pytest.approx(0.0)


def test_rejects_non_positive_prices():
    with pytest.raises(ValueError):
        price_errors([0, 100], [1, 100])
