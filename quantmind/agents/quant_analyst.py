"""
Agent 2: Quant Analyst
Translates an investment thesis into quantifiable signals.
Runs statistical validation (ADF, Hurst exponent, momentum).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from quantmind.agents.base import BaseAgent
from quantmind.state import HedgeFundState, QuantSignal
from quantmind.tools.market_data import compute_returns, fetch_ohlcv


def _adf_test(series: pd.Series) -> dict:
    """Augmented Dickey-Fuller stationarity test."""
    try:
        from statsmodels.tsa.stattools import adfuller
        result = adfuller(series.dropna(), autolag="AIC")
        return {"statistic": round(result[0], 4), "p_value": round(result[1], 4), "stationary": result[1] < 0.05}
    except Exception:
        return {"statistic": None, "p_value": None, "stationary": False}


def _hurst_exponent(series: pd.Series) -> float:
    """Hurst exponent: < 0.5 mean-reverting, > 0.5 trending, = 0.5 random."""
    try:
        lags = range(2, 50)
        tau = [np.std(np.subtract(series[lag:].values, series[:-lag].values)) for lag in lags]
        reg = np.polyfit(np.log(lags), np.log(tau), 1)
        return round(float(reg[0]), 4)
    except Exception:
        return 0.5


def _momentum_stats(returns: pd.Series) -> dict:
    """12-1 month momentum signal."""
    try:
        mom_12_1 = (1 + returns.iloc[-252:-21]).prod() - 1
        mom_1 = (1 + returns.iloc[-21:]).prod() - 1
        return {"12_1_month": round(float(mom_12_1), 4), "1_month": round(float(mom_1), 4)}
    except Exception:
        return {"12_1_month": 0.0, "1_month": 0.0}


def _rsi(close: pd.Series, period: int = 14) -> float:
    """Compute latest RSI."""
    try:
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / (loss + 1e-9)
        rsi_series = 100 - (100 / (1 + rs))
        return round(float(rsi_series.iloc[-1]), 2)
    except Exception:
        return 50.0


def _zscore(series: pd.Series, window: int = 20) -> float:
    """Rolling z-score of the series."""
    try:
        rolling_mean = series.rolling(window).mean()
        rolling_std = series.rolling(window).std()
        z = (series - rolling_mean) / (rolling_std + 1e-9)
        return round(float(z.iloc[-1]), 4)
    except Exception:
        return 0.0


class QuantAnalystAgent(BaseAgent):
    name = "quant_analyst"

    def run(self, state: HedgeFundState) -> dict:
        ticker = state["ticker"]
        thesis = state.get("thesis")
        revision = state.get("revision_count", 0)

        self.log(f"Running quant analysis for {ticker} (revision {revision})...")

        # Fetch price data
        self.log("Downloading historical OHLCV data...")
        df = fetch_ohlcv(ticker, years=2)
        returns = compute_returns(df)
        close = df["close"]

        # Compute all signals
        adf = _adf_test(returns)
        hurst = _hurst_exponent(close)
        momentum = _momentum_stats(returns)
        rsi_val = _rsi(close)
        zscore = _zscore(close)

        # Annualized volatility
        ann_vol = float(returns.std() * np.sqrt(252))

        stats = {
            "adf_test": adf,
            "hurst_exponent": hurst,
            "momentum_12_1": momentum["12_1_month"],
            "momentum_1m": momentum["1_month"],
            "rsi": rsi_val,
            "price_zscore_20d": zscore,
            "annualized_volatility": round(ann_vol, 4),
            "current_price": round(float(close.iloc[-1]), 2),
        }

        self.log(
            f"Stats: Hurst={hurst:.2f} | ADF_p={adf.get('p_value')} | RSI={rsi_val} | "
            f"Mom12-1={momentum['12_1_month']:.1%} | Z-score={zscore:.2f}"
        )

        # Ask LLM to interpret stats and select signal type + params
        past_failures = self.memory.recall(f"{ticker} failed backtest", n=3, ticker_filter=ticker)
        past_ctx = "\n".join(m["content"] for m in past_failures) if past_failures else "None."

        revision_note = ""
        if revision > 0:
            last_result = state.get("backtest_result")
            if last_result:
                revision_note = (
                    f"\n⚠️ REVISION #{revision}: Previous strategy FAILED backtesting. "
                    f"Sharpe={last_result.sharpe_ratio:.2f}, Reason: {last_result.failure_reason}. "
                    f"Try a DIFFERENT signal type or parameter set."
                )

        system = """You are a quantitative analyst specializing in systematic trading strategies.
Given statistical test results, select the best signal type and parameters for a trading strategy.
Output ONLY valid JSON, no extra text."""

        user = f"""
TICKER: {ticker}
THESIS DIRECTION: {thesis.direction if thesis else "unknown"}
THESIS CONFIDENCE: {thesis.confidence_score if thesis else 0.5}

STATISTICAL ANALYSIS:
{json.dumps(stats, indent=2)}

INTERPRETATION GUIDE:
- Hurst < 0.45: strong mean reversion candidate → use mean_reversion signal
- Hurst > 0.55: trending → use momentum signal
- ADF p < 0.05: price series is stationary (mean-reverting property)
- RSI < 30: oversold, potential long entry | RSI > 70: overbought, potential short
- Z-score < -2: statistically cheap | Z-score > 2: statistically expensive

PAST FAILED STRATEGIES FOR THIS TICKER:
{past_ctx}
{revision_note}

Select the most appropriate signal. Output JSON:
{{
  "signal_type": "momentum" | "mean_reversion" | "factor" | "pairs",
  "parameters": {{
    // signal-specific params, e.g. for momentum: {{"fast_period": 20, "slow_period": 50, "holding_period": 5}}
    // for mean_reversion: {{"entry_zscore": 2.0, "exit_zscore": 0.5, "lookback": 20}}
  }},
  "confidence": 0.0-1.0,
  "description": "one sentence explaining signal rationale"
}}
"""

        self.log("Calling GPT-4o for signal selection...")
        raw = self.chat(system, user)

        try:
            clean = raw.strip().strip("```json").strip("```").strip()
            data = json.loads(clean)
            signal = QuantSignal(
                signal_type=data.get("signal_type", "momentum"),
                parameters=data.get("parameters", {}),
                statistical_tests=stats,
                confidence=float(data.get("confidence", 0.5)),
                description=data.get("description", ""),
            )
        except Exception as e:
            self.log(f"JSON parse error: {e}, defaulting to momentum", level="warning")
            signal = QuantSignal(
                signal_type="momentum",
                parameters={"fast_period": 20, "slow_period": 50},
                statistical_tests=stats,
                confidence=0.4,
                description="Default momentum (parse error fallback)",
            )

        self.log(
            f"Signal: {signal.signal_type.upper()} | confidence={signal.confidence:.0%} | {signal.description}",
            level="success",
        )

        return {"quant_signal": signal}
