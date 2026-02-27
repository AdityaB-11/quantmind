"""
FRED (Federal Reserve Economic Data) macro data integration.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from quantmind.config import FRED_API_KEY


MACRO_SERIES = {
    "fed_funds_rate": "FEDFUNDS",
    "cpi_yoy": "CPIAUCSL",
    "unemployment": "UNRATE",
    "gdp_growth": "A191RL1Q225SBEA",
    "10y_treasury": "DGS10",
    "2y_treasury": "DGS2",
    "yield_spread": "T10Y2Y",
    "vix": "VIXCLS",
}


def fetch_macro_snapshot() -> dict[str, Any]:
    """Return latest values of key macro indicators."""
    if not FRED_API_KEY:
        return _mock_macro_snapshot()

    try:
        from fredapi import Fred  # type: ignore
        fred = Fred(api_key=FRED_API_KEY)
        snapshot = {}
        for name, series_id in MACRO_SERIES.items():
            try:
                s = fred.get_series(series_id)
                snapshot[name] = float(s.dropna().iloc[-1])
            except Exception:
                snapshot[name] = None
        # Compute yield curve slope
        if snapshot.get("10y_treasury") and snapshot.get("2y_treasury"):
            snapshot["yield_curve_slope"] = snapshot["10y_treasury"] - snapshot["2y_treasury"]
        return snapshot
    except ImportError:
        return _mock_macro_snapshot()


def fetch_macro_series(series_id: str, years: int = 5) -> Optional[pd.Series]:
    """Fetch a specific FRED series as a pandas Series."""
    if not FRED_API_KEY:
        return None
    try:
        from fredapi import Fred  # type: ignore
        fred = Fred(api_key=FRED_API_KEY)
        return fred.get_series(series_id, observation_start=f"{2025 - years}-01-01")
    except Exception:
        return None


def _mock_macro_snapshot() -> dict[str, Any]:
    """Fallback when FRED key is not set."""
    return {
        "fed_funds_rate": 5.33,
        "cpi_yoy": 3.1,
        "unemployment": 3.9,
        "gdp_growth": 3.1,
        "10y_treasury": 4.25,
        "2y_treasury": 4.60,
        "yield_spread": -0.35,
        "vix": 13.9,
        "yield_curve_slope": -0.35,
        "_source": "mock",
    }
