"""
Agent 3: Strategy Builder
Generates vectorbt-compatible Python strategy code from a QuantSignal.
Uses sandboxed code execution to validate syntax before returning.
"""

from __future__ import annotations

import json

from quantmind.agents.base import BaseAgent
from quantmind.state import HedgeFundState
from quantmind.tools.code_executor import run_code_in_sandbox, syntax_check

# ── Built-in strategy templates ─────────────────────────────────────────────────
# LLM may adapt or generate alternatives; these serve as prompting examples.

_MOMENTUM_TEMPLATE = '''
import vectorbt as vbt
import pandas as pd

def run_strategy(close: pd.Series, fast: int = {fast}, slow: int = {slow}) -> dict:
    """SMA crossover momentum strategy."""
    fast_ma = close.rolling(fast).mean()
    slow_ma = close.rolling(slow).mean()
    entries = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
    exits = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))
    return {{"entries": entries, "exits": exits}}
'''

_MEAN_REVERSION_TEMPLATE = '''
import vectorbt as vbt
import pandas as pd

def run_strategy(close: pd.Series, lookback: int = {lookback}, entry_z: float = {entry_z}, exit_z: float = {exit_z}) -> dict:
    """Z-score mean reversion strategy."""
    rolling_mean = close.rolling(lookback).mean()
    rolling_std = close.rolling(lookback).std()
    z = (close - rolling_mean) / (rolling_std + 1e-9)
    entries = z < -entry_z           # buy when oversold
    exits = z > -exit_z              # exit when reverted
    short_entries = z > entry_z      # short when overbought
    short_exits = z < exit_z
    return {{"entries": entries, "exits": exits, "short_entries": short_entries, "short_exits": short_exits}}
'''


class StrategyBuilderAgent(BaseAgent):
    name = "strategy_builder"

    def run(self, state: HedgeFundState) -> dict:
        ticker = state["ticker"]
        signal = state.get("quant_signal")
        revision = state.get("revision_count", 0)

        if signal is None:
            self.log("No signal available — cannot build strategy.", level="error")
            return {"last_error": "No quant signal"}

        self.log(f"Building {signal.signal_type} strategy (revision {revision})...")

        params = signal.parameters

        system = """You are an expert quantitative developer.
Write a clean, self-contained Python function called `run_strategy(close: pd.Series) -> dict`
that implements the given trading signal using vectorbt-compatible boolean Series.
The function must return a dict with at least "entries" and "exits" keys (boolean pd.Series).
Output ONLY the Python code, no explanation, no markdown fences."""

        hint = ""
        if signal.signal_type == "momentum":
            fast = params.get("fast_period", 20)
            slow = params.get("slow_period", 50)
            hint = f"Use SMA crossover: fast={fast}, slow={slow} period moving averages."
        elif signal.signal_type == "mean_reversion":
            lb = params.get("lookback", 20)
            ez = params.get("entry_zscore", 2.0)
            xz = params.get("exit_zscore", 0.5)
            hint = f"Use z-score mean reversion: lookback={lb}, enter at z<{-ez}, exit at z>{-xz}."
        else:
            hint = f"Implement a {signal.signal_type} strategy with parameters: {json.dumps(params)}."

        revision_note = ""
        if revision > 0:
            br = state.get("backtest_result")
            reason = br.failure_reason if br else "unknown"
            revision_note = f"\n⚠️ REVISION {revision}: Previous code FAILED with: {reason}. Fix and improve."

        user = f"""
TICKER: {ticker}
SIGNAL TYPE: {signal.signal_type}
PARAMETERS: {json.dumps(params)}
DESCRIPTION: {signal.description}
HINT: {hint}
{revision_note}

Write the `run_strategy(close: pd.Series) -> dict` function.
Do not import vectorbt — it will be imported outside.
Only import pandas and numpy if needed.
"""

        self.log("Generating strategy code with GPT-4o...")
        code = self.chat(system, user)

        # Strip markdown fences
        code = code.strip()
        for fence in ["```python", "```"]:
            code = code.replace(fence, "").strip()

        # Syntax check
        ok, err = syntax_check(code)
        if not ok:
            self.log(f"Syntax error in generated code: {err}. Falling back to template.", level="warning")
            code = self._fallback_code(signal)

        # Dry-run validation
        test_run = run_code_in_sandbox(
            code=code + "\nprint('syntax ok')",
            setup="import pandas as pd\nimport numpy as np",
            timeout=10,
        )
        if not test_run["success"]:
            self.log(f"Code dry-run failed: {test_run['stderr'][:200]}. Using fallback.", level="warning")
            code = self._fallback_code(signal)

        meta = {
            "signal_type": signal.signal_type,
            "parameters": params,
            "revision": revision,
        }

        self.log(f"Strategy code generated ({len(code)} chars).", level="success")
        return {"strategy_code": code, "strategy_metadata": meta}

    def _fallback_code(self, signal) -> str:
        params = signal.parameters
        if signal.signal_type == "mean_reversion":
            lb = params.get("lookback", 20)
            ez = params.get("entry_zscore", 2.0)
            xz = params.get("exit_zscore", 0.5)
            return _MEAN_REVERSION_TEMPLATE.format(lookback=lb, entry_z=ez, exit_z=xz)
        # Default: momentum
        fast = params.get("fast_period", 20)
        slow = params.get("slow_period", 50)
        return _MOMENTUM_TEMPLATE.format(fast=fast, slow=slow)
