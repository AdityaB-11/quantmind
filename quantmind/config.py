"""
QuantMind — Multi-Agent AI Hedge Fund Simulation

Configuration: loads env vars, initialises LLM, shared settings.
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


# ── LLM ────────────────────────────────────────────────────────────────────────

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")


@lru_cache(maxsize=1)
def get_llm(temperature: float = 0.1) -> ChatOpenAI:
    """Return a cached LLM instance."""
    if LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic  # type: ignore

        return ChatAnthropic(model=LLM_MODEL, temperature=temperature)  # type: ignore
    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=temperature,
        api_key=os.getenv("OPENAI_API_KEY"),
    )


# ── Data Sources ────────────────────────────────────────────────────────────────

POLYGON_API_KEY: str = os.getenv("POLYGON_API_KEY", "")
ALPHA_VANTAGE_KEY: str = os.getenv("ALPHA_VANTAGE_KEY", "")
FRED_API_KEY: str = os.getenv("FRED_API_KEY", "")

# ── Broker ──────────────────────────────────────────────────────────────────────

ALPACA_API_KEY: str = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY: str = os.getenv("ALPACA_SECRET_KEY", "")
ALPACA_BASE_URL: str = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

# ── Memory ──────────────────────────────────────────────────────────────────────

CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./.chroma_db")

# ── Simulation Parameters ───────────────────────────────────────────────────────

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
MAX_REVISION_LOOPS: int = int(os.getenv("MAX_REVISION_LOOPS", "3"))
BACKTEST_SHARPE_THRESHOLD: float = float(os.getenv("BACKTEST_SHARPE_THRESHOLD", "0.5"))
KELLY_FRACTION: float = float(os.getenv("KELLY_FRACTION", "0.5"))

# ── Backtest Defaults ───────────────────────────────────────────────────────────

BACKTEST_YEARS: int = 2
INITIAL_CASH: float = 100_000.0
