"""
Agent 5: Risk Manager
Checks portfolio VaR, position correlation, and sizes positions via Kelly criterion.
Acts as a gatekeeper — approves, rejects, or escalates to CIO.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from quantmind.agents.base import BaseAgent
from quantmind.config import KELLY_FRACTION
from quantmind.state import HedgeFundState, RiskAssessment
from quantmind.tools.alpaca_tools import get_portfolio_snapshot
from quantmind.tools.market_data import compute_returns, fetch_ohlcv


def _compute_historical_var(returns: pd.Series, confidence: float = 0.95, portfolio_value: float = 100_000) -> float:
    """1-day VaR via historical simulation."""
    try:
        quantile = returns.quantile(1 - confidence)
        return abs(float(quantile) * portfolio_value)
    except Exception:
        return 0.0


def _position_correlation(new_returns: pd.Series, positions: list[dict]) -> float:
    """Max pairwise correlation between new strategy and existing positions."""
    if not positions:
        return 0.0
    try:
        max_corr = 0.0
        for pos in positions[:5]:  # check top 5 positions
            symbol = pos.get("symbol", "")
            try:
                pos_df = fetch_ohlcv(symbol, years=1)
                pos_returns = compute_returns(pos_df)
                aligned = pd.concat([new_returns, pos_returns], axis=1).dropna()
                if len(aligned) > 20:
                    corr = float(aligned.corr().iloc[0, 1])
                    max_corr = max(max_corr, abs(corr))
            except Exception:
                continue
        return round(max_corr, 4)
    except Exception:
        return 0.0


def _kelly_criterion(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """Kelly fraction: f = (p*b - q) / b where b = avg_win/avg_loss."""
    try:
        q = 1 - win_rate
        b = avg_win / max(avg_loss, 0.001)
        kelly = (win_rate * b - q) / max(b, 0.001)
        return max(0.0, min(kelly * KELLY_FRACTION, 0.20))  # cap at 20%
    except Exception:
        return 0.02  # default 2%


class RiskManagerAgent(BaseAgent):
    name = "risk_manager"

    def run(self, state: HedgeFundState) -> dict:
        ticker = state["ticker"]
        backtest = state.get("backtest_result")
        thesis = state.get("thesis")

        if not backtest or not backtest.passed:
            self.log("Backtest not passed — skipping risk check.", level="warning")
            return {"risk_assessment": RiskAssessment(rejected_reason="Backtest not passed")}

        self.log(f"Running risk assessment for {ticker} strategy...")

        # 1. Get current portfolio
        self.log("Fetching current Alpaca portfolio...")
        portfolio = get_portfolio_snapshot()
        equity = portfolio.get("equity", 100_000)
        positions = portfolio.get("positions", [])

        # 2. Compute strategy VaR
        df = fetch_ohlcv(ticker, years=1)
        returns = compute_returns(df)
        var_95 = _compute_historical_var(returns, confidence=0.95, portfolio_value=equity)

        # 3. Correlation check
        self.log(f"Checking correlation with {len(positions)} existing positions...")
        correlation = _position_correlation(returns, positions)

        # 4. Kelly position sizing
        win_rate = backtest.win_rate
        # Estimate avg win/loss from total return and win rate
        num_trades = max(backtest.num_trades, 1)
        avg_win = (backtest.total_return * 0.6) / max(win_rate * num_trades, 1)
        avg_loss = (abs(backtest.max_drawdown) * 0.4) / max((1 - win_rate) * num_trades, 1)
        kelly_pct = _kelly_criterion(win_rate, avg_win, avg_loss)

        self.log(
            f"VaR(95%)=${var_95:,.0f} | Max Correlation={correlation:.2f} | "
            f"Kelly Position={kelly_pct:.1%}"
        )

        # 5. Decision logic
        assessment = RiskAssessment(
            var_95=round(var_95, 2),
            portfolio_correlation=correlation,
            kelly_fraction=round(kelly_pct, 4),
            position_size_pct=round(kelly_pct * 100, 2),
        )

        # Hard rejection rules
        if correlation > 0.8:
            assessment.approved = False
            assessment.rejection_reason = f"Correlation {correlation:.2f} > 0.8 with existing positions — too concentrated"
            self.log(assessment.rejection_reason, level="warning")
        elif var_95 > equity * 0.05:
            assessment.approved = False
            assessment.rejection_reason = f"VaR ${var_95:,.0f} exceeds 5% of portfolio (${equity * 0.05:,.0f})"
            assessment.requires_cio_approval = True
            self.log(f"High VaR — escalating to CIO", level="warning")
        elif kelly_pct < 0.005:
            assessment.approved = False
            assessment.rejection_reason = f"Kelly fraction {kelly_pct:.3f} too small — strategy edge insufficient"
            self.log(assessment.rejection_reason, level="warning")
        else:
            assessment.approved = True
            self.log(
                f"✅ Risk APPROVED: Size={kelly_pct:.1%} | VaR=${var_95:,.0f} | Corr={correlation:.2f}",
                level="success",
            )

        # 6. LLM commentary
        system = "You are a risk manager at a hedge fund. Provide a concise 2-sentence risk commentary."
        user = f"""
Strategy: {ticker} {thesis.direction if thesis else 'unknown'}
Sharpe: {backtest.sharpe_ratio:.2f} | MaxDD: {backtest.max_drawdown:.1%} | Win Rate: {win_rate:.1%}
VaR(95%): ${var_95:,.0f} | Portfolio Correlation: {correlation:.2f} | Kelly: {kelly_pct:.1%}
Decision: {"APPROVED" if assessment.approved else "REJECTED"}
Write a brief risk commentary.
"""
        assessment.commentary = self.chat(system, user)

        new_state: dict = {"risk_assessment": assessment}
        if assessment.requires_cio_approval:
            new_state["awaiting_cio_approval"] = True
        return new_state
