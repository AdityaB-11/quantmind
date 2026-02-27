"""
LangGraph StateGraph orchestrating the QuantMind hedge fund simulation.

Flow:
  START → research_analyst → quant_analyst → strategy_builder → backtester
         ↗ (revision loop, max 3x) ← ──────────────────────────────────────↙ (fail)
  → risk_manager → [cio gate if needed] → portfolio_manager → auditor → END
"""

from __future__ import annotations

import uuid
from typing import Literal

from langgraph.graph import END, START, StateGraph

from quantmind.agents import (
    AuditorAgent,
    BacktesterAgent,
    PortfolioManagerAgent,
    QuantAnalystAgent,
    ResearchAnalystAgent,
    RiskManagerAgent,
    StrategyBuilderAgent,
)
from quantmind.config import MAX_REVISION_LOOPS
from quantmind.state import HedgeFundState


# ── Instantiate agents ───────────────────────────────────────────────────────────
research_agent = ResearchAnalystAgent()
quant_agent = QuantAnalystAgent()
strategy_agent = StrategyBuilderAgent()
backtest_agent = BacktesterAgent()
risk_agent = RiskManagerAgent()
portfolio_agent = PortfolioManagerAgent()
audit_agent = AuditorAgent()


# ── Conditional edge functions ────────────────────────────────────────────────────

def should_revision_or_risk(
    state: HedgeFundState,
) -> Literal["quant_analyst", "risk_manager", "auditor"]:
    """After backtester: loop back to quant if failed, else continue to risk."""
    backtest = state.get("backtest_result")
    revision = state.get("revision_count", 0)

    if backtest and backtest.passed:
        return "risk_manager"
    if revision >= MAX_REVISION_LOOPS:
        # Too many revisions – send to auditor to log the failure
        return "auditor"
    return "quant_analyst"


def should_cio_or_portfolio(
    state: HedgeFundState,
) -> Literal["portfolio_manager", "auditor"]:
    """After risk manager: go straight to portfolio OR fail out."""
    risk = state.get("risk_assessment")
    if risk and risk.approved:
        return "portfolio_manager"
    if risk and risk.requires_cio_approval and state.get("cio_decision") == "approved":
        return "portfolio_manager"
    # Rejected by risk or pending CIO → log and end
    return "auditor"


# ── Build the StateGraph ─────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    g = StateGraph(HedgeFundState)

    # Add nodes
    g.add_node("research_analyst", research_agent)
    g.add_node("quant_analyst", quant_agent)
    g.add_node("strategy_builder", strategy_agent)
    g.add_node("backtester", backtest_agent)
    g.add_node("risk_manager", risk_agent)
    g.add_node("portfolio_manager", portfolio_agent)
    g.add_node("auditor", audit_agent)

    # Static edges
    g.add_edge(START, "research_analyst")
    g.add_edge("research_analyst", "quant_analyst")
    g.add_edge("quant_analyst", "strategy_builder")
    g.add_edge("strategy_builder", "backtester")
    g.add_edge("portfolio_manager", "auditor")
    g.add_edge("auditor", END)

    # Conditional edges
    g.add_conditional_edges(
        "backtester",
        should_revision_or_risk,
        {
            "quant_analyst": "quant_analyst",     # revision loop
            "risk_manager": "risk_manager",
            "auditor": "auditor",                  # max revisions reached
        },
    )
    g.add_conditional_edges(
        "risk_manager",
        should_cio_or_portfolio,
        {
            "portfolio_manager": "portfolio_manager",
            "auditor": "auditor",
        },
    )

    return g


def create_initial_state(ticker: str, timeframe: str = "2y") -> HedgeFundState:
    """Create the initial empty state for a new simulation run."""
    return HedgeFundState(
        ticker=ticker,
        timeframe=timeframe,
        run_id=str(uuid.uuid4())[:8],
        thesis=None,
        quant_signal=None,
        strategy_code=None,
        strategy_metadata={},
        backtest_result=None,
        risk_assessment=None,
        portfolio_state=None,
        audit_report=None,
        revision_count=0,
        awaiting_cio_approval=False,
        cio_decision=None,
        cio_comment="",
        agent_logs=[],
        last_error=None,
    )


def run_simulation(ticker: str, timeframe: str = "2y") -> HedgeFundState:
    """
    Run the full hedge fund simulation pipeline for a given ticker.

    Returns the final HedgeFundState with all agent outputs.
    """
    graph = build_graph().compile()
    initial_state = create_initial_state(ticker, timeframe)
    final_state = graph.invoke(initial_state)
    return final_state
