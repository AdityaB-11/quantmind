"""
LangGraph shared state schema for the QuantMind hedge fund simulation.

All agents read from and write to a single HedgeFundState instance that
flows through the StateGraph.
"""

from __future__ import annotations

from typing import Annotated, Any, Optional
import operator
from dataclasses import dataclass, field
from typing_extensions import TypedDict


# ── Sub-models (plain dataclasses for speed) ────────────────────────────────────

@dataclass
class AgentMessage:
    """A log entry produced by an agent for the dashboard feed."""
    agent: str
    level: str        # "info" | "warning" | "error" | "success"
    message: str
    timestamp: str = ""


@dataclass
class InvestmentThesis:
    ticker: str
    direction: str        # "long" | "short" | "neutral"
    rationale: str
    confidence_score: float   # 0.0 – 1.0
    key_risks: list[str] = field(default_factory=list)
    time_horizon: str = "medium"   # "short" | "medium" | "long"
    catalysts: list[str] = field(default_factory=list)


@dataclass
class QuantSignal:
    signal_type: str      # "momentum" | "mean_reversion" | "pairs" | "factor"
    parameters: dict[str, Any] = field(default_factory=dict)
    statistical_tests: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    description: str = ""


@dataclass
class BacktestResult:
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    total_return: float = 0.0
    win_rate: float = 0.0
    num_trades: int = 0
    in_sample_sharpe: float = 0.0
    out_of_sample_sharpe: float = 0.0
    passed: bool = False
    failure_reason: str = ""
    equity_curve: list[float] = field(default_factory=list)


@dataclass
class RiskAssessment:
    approved: bool = False
    position_size_pct: float = 0.0   # % of portfolio
    var_95: float = 0.0              # 1-day 95% VaR in $
    portfolio_correlation: float = 0.0
    kelly_fraction: float = 0.0
    rejection_reason: str = ""
    requires_cio_approval: bool = False
    commentary: str = ""


@dataclass
class PortfolioState:
    equity: float = 0.0
    cash: float = 0.0
    positions: list[dict[str, Any]] = field(default_factory=list)
    open_orders: list[dict[str, Any]] = field(default_factory=list)
    last_trade: Optional[dict[str, Any]] = None


@dataclass
class AuditReport:
    period: str = ""
    strategies_evaluated: int = 0
    win_rate: float = 0.0
    avg_sharpe: float = 0.0
    learnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


# ── Main LangGraph State ────────────────────────────────────────────────────────

class HedgeFundState(TypedDict):
    # ── Input ──────────────────────────────────────────────────────────────────
    ticker: str
    timeframe: str                      # e.g. "1y", "2y"
    run_id: str                         # unique ID per simulation run

    # ── Agent Outputs (accumulated through the graph) ───────────────────────────
    thesis: Optional[InvestmentThesis]
    quant_signal: Optional[QuantSignal]
    strategy_code: Optional[str]
    strategy_metadata: dict[str, Any]
    backtest_result: Optional[BacktestResult]
    risk_assessment: Optional[RiskAssessment]
    portfolio_state: Optional[PortfolioState]
    audit_report: Optional[AuditReport]

    # ── Control Flow ────────────────────────────────────────────────────────────
    revision_count: int                 # how many times backtester→quant looped
    awaiting_cio_approval: bool         # human-in-the-loop gate
    cio_decision: Optional[str]         # "approved" | "rejected" | None
    cio_comment: str

    # ── Logging (append-only for dashboard) ────────────────────────────────────
    agent_logs: Annotated[list[AgentMessage], operator.add]

    # ── Error tracking ─────────────────────────────────────────────────────────
    last_error: Optional[str]
