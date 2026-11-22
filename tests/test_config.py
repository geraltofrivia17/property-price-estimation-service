from datetime import date

import pytest

from property_price.config import load_settings, validate_windows


def test_repository_settings_load_and_windows_are_ordered():
    s = load_settings()
    assert s.windows["train"][0] == date(2023, 1, 1)
    assert s.windows["final"][1] == date(2026, 9, 30)


def test_overlapping_windows_are_rejected():
    windows = {
        "train": (date(2023, 1, 1), date(2024, 12, 31)),
        "validation": (date(2024, 12, 1), date(2025, 6, 30)),
        "test": (date(2025, 7, 1), date(2025, 12, 31)),
        "final": (date(2026, 1, 1), date(2026, 9, 30)),
    }
    with pytest.raises(ValueError, match="overlaps"):
        validate_windows(windows)
