"""Assign each sale to its fixed evaluation window by sale date."""

from __future__ import annotations

from property_price.config import WINDOW_NAMES, Settings


def window_case(settings: Settings, column: str = "sale_date") -> str:
    parts = [
        f"WHEN {column} BETWEEN DATE '{start}' AND DATE '{end}' THEN '{name}'"
        for name, (start, end) in ((n, settings.windows[n]) for n in WINDOW_NAMES)
    ]
    return "CASE " + " ".join(parts) + " ELSE NULL END"
