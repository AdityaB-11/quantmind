"""
QuantMind test suite — uses mocked LLM and data to avoid API calls.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from quantmind.state import (
    BacktestResult,
    HedgeFundState,
    InvestmentThesis,
    QuantSignal,
    RiskAssessment,
)
from quantmind.tools.code_executor import run_code_in_sandbox, syntax_check
from quantmind.tools.macro_data import _mock_macro_snapshot


# ── State schema tests ───────────────────────────────────────────────────────────

def test_backtest_result_defaults():
    r = BacktestResult()
    assert r.sharpe_ratio == 0.0
    assert r.passed is False


def test_investment_thesis_fields():
    t = InvestmentThesis(
        ticker="AAPL",
        direction="long",
        rationale="Strong iPhone cycle",
        confidence_score=0.78,
    )
    assert t.ticker == "AAPL"
    assert t.confidence_score == 0.78


def test_quant_signal_defaults():
    s = QuantSignal(signal_type="momentum")
    assert s.confidence == 0.0
    assert s.parameters == {}


# ── Code executor tests ──────────────────────────────────────────────────────────

def test_syntax_check_valid():
    ok, err = syntax_check("def foo():\n    return 42")
    assert ok is True
    assert err == ""


def test_syntax_check_invalid():
    ok, err = syntax_check("def foo(\n    return 42")
    assert ok is False
    assert err != ""


def test_sandbox_success():
    result = run_code_in_sandbox("print('hello quantmind')")
    assert result["success"] is True
    assert "hello quantmind" in result["stdout"]


def test_sandbox_timeout():
    result = run_code_in_sandbox("import time; time.sleep(100)", timeout=2)
    assert result["success"] is False
    assert "timed out" in result["stderr"].lower()


def test_sandbox_error():
    result = run_code_in_sandbox("raise ValueError('test error')")
    assert result["success"] is False


# ── Macro data tests ─────────────────────────────────────────────────────────────

def test_mock_macro_snapshot():
    snap = _mock_macro_snapshot()
    assert "fed_funds_rate" in snap
    assert "vix" in snap
    assert snap["_source"] == "mock"


# ── Kelly criterion test (inline) ────────────────────────────────────────────────

def test_kelly_criterion():
    from quantmind.agents.risk_manager import _kelly_criterion
    # 60% win rate, 2:1 reward/risk
    kelly = _kelly_criterion(win_rate=0.6, avg_win=0.02, avg_loss=0.01)
    assert 0 < kelly <= 0.20  # capped at 20%


# ── Statistical tools ────────────────────────────────────────────────────────────

def test_hurst_exponent():
    from quantmind.agents.quant_analyst import _hurst_exponent
    # Random walk should be ~0.5
    np.random.seed(42)
    rw = pd.Series(np.cumsum(np.random.randn(500)))
    h = _hurst_exponent(rw)
    assert 0.3 < h < 0.8  # broad range for statistical tests


def test_adf_test_stationary():
    from quantmind.agents.quant_analyst import _adf_test
    # White noise is stationary
    np.random.seed(0)
    noise = pd.Series(np.random.randn(300))
    result = _adf_test(noise)
    assert result["stationary"] is True


def test_rsi_range():
    from quantmind.agents.quant_analyst import _rsi
    np.random.seed(1)
    close = pd.Series(100 + np.cumsum(np.random.randn(100)))
    rsi = _rsi(close)
    assert 0 <= rsi <= 100


# ── Graph state flow test (mocked) ──────────────────────────────────────────────

def test_create_initial_state():
    from quantmind.graph.hedge_fund_graph import create_initial_state
    state = create_initial_state("MSFT")
    assert state["ticker"] == "MSFT"
    assert state["revision_count"] == 0
    assert state["awaiting_cio_approval"] is False
    assert state["agent_logs"] == []
