"""
Agent 4: Backtester
Executes generated strategy code through vectorbt on 2 years of historical data.
Computes Sharpe, max drawdown, Calmar, win rate, and flags overfitting.
"""

from __future__ import annotations

import traceback
from dataclasses import asdict

import numpy as np
import pandas as pd

from quantmind.agents.base import BaseAgent
from quantmind.config import BACKTEST_SHARPE_THRESHOLD, BACKTEST_YEARS, INITIAL_CASH
from quantmind.state import BacktestResult, HedgeFundState
from quantmind.tools.market_data import fetch_ohlcv


def _run_vectorbt(close: pd.Series, entries: pd.Series, exits: pd.Series) -> dict:
    """Execute backtest with vectorbt and return performance dict."""
    import vectorbt as vbt

    pf = vbt.Portfolio.from_signals(
        close,
        entries=entries.fillna(False),
        exits=exits.fillna(False),
        init_cash=INITIAL_CASH,
        fees=0.001,   # 10bps commissions
        slippage=0.001,
    )
    stats = pf.stats()
    equity = pf.value()

    sharpe = float(stats.get("Sharpe Ratio", 0) or 0)
    max_dd = float(stats.get("Max Drawdown [%]", 0) or 0) / 100
    total_return = float(stats.get("Total Return [%]", 0) or 0) / 100
    win_rate = float(stats.get("Win Rate [%]", 0) or 0) / 100
    num_trades = int(stats.get("Total Trades", 0) or 0)

    # Calmar = annualized return / max drawdown
    annualized_return = (1 + total_return) ** (252 / max(len(close), 1)) - 1
    calmar = annualized_return / max(abs(max_dd), 0.001)

    return {
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "total_return": total_return,
        "win_rate": win_rate,
        "num_trades": num_trades,
        "equity": equity.tolist() if hasattr(equity, "tolist") else list(equity),
    }


class BacktesterAgent(BaseAgent):
    name = "backtester"

    def run(self, state: HedgeFundState) -> dict:
        ticker = state["ticker"]
        code = state.get("strategy_code")
        signal = state.get("quant_signal")
        revision = state.get("revision_count", 0)

        if not code:
            self.log("No strategy code to backtest.", level="error")
            return {"backtest_result": BacktestResult(failure_reason="No strategy code")}

        self.log(f"Loading {BACKTEST_YEARS}y of {ticker} data for backtest...")
        df = fetch_ohlcv(ticker, years=BACKTEST_YEARS)
        close = df["close"]

        # Train/test split: 70% in-sample / 30% out-of-sample
        split_idx = int(len(close) * 0.7)
        close_is = close.iloc[:split_idx]
        close_oos = close.iloc[split_idx:]

        in_sharpe, out_sharpe = 0.0, 0.0
        result = BacktestResult()

        # ── Run on full period ────────────────────────────────────────────────────
        try:
            exec_globals: dict = {}
            exec(code, exec_globals)
            run_fn = exec_globals.get("run_strategy")
            if run_fn is None:
                raise ValueError("run_strategy function not found in code")

            self.log("Running full-period backtest...")
            out = run_fn(close)
            entries, exits = out.get("entries"), out.get("exits")

            full_stats = _run_vectorbt(close, entries, exits)

            result.sharpe_ratio = round(full_stats["sharpe"], 3)
            result.max_drawdown = round(full_stats["max_drawdown"], 4)
            result.calmar_ratio = round(full_stats["calmar"], 3)
            result.total_return = round(full_stats["total_return"], 4)
            result.win_rate = round(full_stats["win_rate"], 4)
            result.num_trades = full_stats["num_trades"]
            result.equity_curve = full_stats["equity"][-252:]  # last year for display

            # ── Walk-forward validation ─────────────────────────────────────────
            if len(close_is) > 60 and len(close_oos) > 30:
                is_out = run_fn(close_is)
                oos_out = run_fn(close_oos)
                is_stats = _run_vectorbt(close_is, is_out["entries"], is_out["exits"])
                oos_stats = _run_vectorbt(close_oos, oos_out["entries"], oos_out["exits"])
                in_sharpe = is_stats["sharpe"]
                out_sharpe = oos_stats["sharpe"]
                result.in_sample_sharpe = round(in_sharpe, 3)
                result.out_of_sample_sharpe = round(out_sharpe, 3)

        except Exception as e:
            error_msg = str(e)[:300]
            tb = traceback.format_exc()[-400:]
            self.log(f"Backtest execution error: {error_msg}", level="error")
            result.failure_reason = f"Execution error: {error_msg}"
            result.passed = False

            self.memory.save_strategy_outcome(
                ticker, code[:200], signal.signal_type if signal else "unknown",
                sharpe=0.0, passed=False, failure_reason=error_msg
            )
            return {"backtest_result": result, "revision_count": revision + 1}

        # ── Evaluate pass / fail ─────────────────────────────────────────────────
        sharpe = result.sharpe_ratio
        overfit = in_sharpe > 0 and out_sharpe < in_sharpe * 0.5

        self.log(
            f"Full Sharpe={sharpe:.2f} | Max DD={result.max_drawdown:.1%} | "
            f"Calmar={result.calmar_ratio:.2f} | Trades={result.num_trades} | "
            f"IS={in_sharpe:.2f} OOS={out_sharpe:.2f}"
        )

        if sharpe < BACKTEST_SHARPE_THRESHOLD:
            result.failure_reason = f"Sharpe {sharpe:.2f} below threshold {BACKTEST_SHARPE_THRESHOLD}"
            result.passed = False
            self.log(result.failure_reason, level="warning")
        elif overfit:
            result.failure_reason = f"Overfitting detected: IS Sharpe={in_sharpe:.2f} >> OOS={out_sharpe:.2f}"
            result.passed = False
            self.log(result.failure_reason, level="warning")
        elif result.num_trades < 5:
            result.failure_reason = f"Too few trades: {result.num_trades}"
            result.passed = False
            self.log(result.failure_reason, level="warning")
        else:
            result.passed = True
            self.log(
                f"✅ Backtest PASSED: Sharpe={sharpe:.2f} | Return={result.total_return:.1%}",
                level="success",
            )

        # Save outcome to memory
        self.memory.save_strategy_outcome(
            ticker,
            f"Signal: {signal.signal_type if signal else 'unknown'} | Params: {state.get('strategy_metadata', {})}",
            signal_type=signal.signal_type if signal else "unknown",
            sharpe=sharpe,
            passed=result.passed,
            failure_reason=result.failure_reason,
        )

        new_revision = revision + (0 if result.passed else 1)
        return {"backtest_result": result, "revision_count": new_revision}
