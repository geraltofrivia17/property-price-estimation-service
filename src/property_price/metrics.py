"""Error measures for price estimates.

Median absolute percentage error and the share within 10% and 20% are the headline measures.
Mean absolute percentage error is reported only alongside them: a few very low recorded prices
make it unstable.
"""

from __future__ import annotations

import numpy as np


def price_errors(actual, predicted) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("actual and predicted must be non-empty and the same length")
    if np.any(actual <= 0):
        raise ValueError("actual prices must be positive")
    error = predicted - actual
    pct = np.abs(error) / actual
    return {
        "n": int(actual.size),
        "mae": float(np.mean(np.abs(error))),
        "median_abs_error": float(np.median(np.abs(error))),
        "median_abs_pct_error": float(100 * np.median(pct)),
        "within_10_pct": float(100 * np.mean(pct <= 0.10)),
        "within_20_pct": float(100 * np.mean(pct <= 0.20)),
        "median_signed_pct_error": float(100 * np.median(error / actual)),
        "mape": float(100 * np.mean(pct)),
    }
