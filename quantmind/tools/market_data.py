"""
Market data tools — yfinance (free) + Polygon.io (optional real-time).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Optional

import pandas as pd
import yfinance as yf

from quantmind.config import POLYGON_API_KEY


def fetch_ohlcv(ticker: str, years: int = 2) -> pd.DataFrame:
    """Download OHLCV from yfinance (no key required)."""
    end = datetime.now()
    start = end - timedelta(days=365 * years)
    df = yf.download(ticker, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No price data found for {ticker}")
    df.columns = [c.lower() for c in df.columns]
    return df.dropna()


def fetch_company_info(ticker: str) -> dict[str, Any]:
    """Return basic company info from yfinance."""
    t = yf.Ticker(ticker)
    info = t.info or {}
    return {
        "name": info.get("longName", ticker),
        "sector": info.get("sector", "Unknown"),
        "industry": info.get("industry", "Unknown"),
        "market_cap": info.get("marketCap"),
        "pe_ratio": info.get("trailingPE"),
        "description": info.get("longBusinessSummary", "")[:1000],
        "analyst_target": info.get("targetMeanPrice"),
        "recommendation": info.get("recommendationKey", "none"),
        "52w_high": info.get("fiftyTwoWeekHigh"),
        "52w_low": info.get("fiftyTwoWeekLow"),
    }


def fetch_news(ticker: str, limit: int = 10) -> list[dict[str, Any]]:
    """Fetch recent news for a ticker. Uses Polygon if key is set, else yfinance."""
    if POLYGON_API_KEY:
        return _fetch_polygon_news(ticker, limit)
    return _fetch_yfinance_news(ticker, limit)


def _fetch_yfinance_news(ticker: str, limit: int) -> list[dict[str, Any]]:
    t = yf.Ticker(ticker)
    news = t.news or []
    results = []
    for item in news[:limit]:
        results.append({
            "title": item.get("title", ""),
            "summary": item.get("summary", ""),
            "source": item.get("publisher", ""),
            "url": item.get("link", ""),
            "published": item.get("providerPublishTime", ""),
        })
    return results


def _fetch_polygon_news(ticker: str, limit: int) -> list[dict[str, Any]]:
    try:
        import httpx
        url = "https://api.polygon.io/v2/reference/news"
        params = {"ticker": ticker, "limit": limit, "apiKey": POLYGON_API_KEY, "order": "desc"}
        resp = httpx.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json().get("results", [])
        return [
            {
                "title": item.get("title", ""),
                "summary": item.get("description", ""),
                "source": item.get("publisher", {}).get("name", ""),
                "url": item.get("article_url", ""),
                "published": item.get("published_utc", ""),
            }
            for item in data
        ]
    except Exception:
        return _fetch_yfinance_news(ticker, limit)


def compute_returns(df: pd.DataFrame) -> pd.Series:
    """Daily log returns from close prices."""
    return df["close"].pct_change().dropna()
