"""
Agent 7: Auditor / Reflection Agent
Reviews performance, extracts learnings, and writes them back to ChromaDB
to create a closed feedback loop for the research + quant agents.
"""

from __future__ import annotations

import json
from datetime import datetime

from quantmind.agents.base import BaseAgent
from quantmind.memory.vector_store import AgentMemory
from quantmind.state import AuditReport, HedgeFundState


class AuditorAgent(BaseAgent):
    name = "auditor"

    def __init__(self):
        super().__init__()
        # Auditor can read all agent memories for cross-agent reflection
        self._all_memories = {
            name: AgentMemory(name)
            for name in ["research_analyst", "quant_analyst", "backtester", "risk_manager"]
        }

    def run(self, state: HedgeFundState) -> dict:
        ticker = state["ticker"]
        backtest = state.get("backtest_result")
        risk = state.get("risk_assessment")
        thesis = state.get("thesis")
        portfolio = state.get("portfolio_state")
        revision_count = state.get("revision_count", 0)

        self.log(f"Running audit for {ticker} strategy cycle...")

        # Gather context
        bt_summary = ""
        if backtest:
            bt_summary = (
                f"Sharpe={backtest.sharpe_ratio:.2f}, MaxDD={backtest.max_drawdown:.1%}, "
                f"Calmar={backtest.calmar_ratio:.2f}, Trades={backtest.num_trades}, "
                f"Passed={backtest.passed}"
            )

        risk_summary = ""
        if risk:
            risk_summary = (
                f"Approved={risk.approved}, VaR=${risk.var_95:,.0f}, "
                f"Corr={risk.portfolio_correlation:.2f}, Size={risk.position_size_pct:.1f}%"
            )

        # Recall recent learnings from backtester memory
        past_outcomes = self.memory.recall(f"strategy outcomes {ticker}", n=5, ticker_filter=ticker)
        outcomes_text = "\n".join(m["content"][:200] for m in past_outcomes) or "No prior outcomes."

        system = """You are a performance auditor at a hedge fund. 
Review the completed strategy cycle and produce actionable learnings and recommendations.
Output ONLY valid JSON."""

        user = f"""
TICKER: {ticker}
THESIS: {thesis.direction if thesis else "N/A"} | Confidence: {thesis.confidence_score if thesis else "N/A"}
BACKTEST: {bt_summary or "N/A"}
RISK: {risk_summary or "N/A"}
REVISION LOOPS: {revision_count}

RECENT PAST OUTCOMES FOR THIS TICKER:
{outcomes_text}

Produce a JSON audit report:
{{
  "strategies_evaluated": {1 + revision_count},
  "win_rate": 0.0-1.0 (was the final strategy a pass?),
  "avg_sharpe": float (from backtest above),
  "learnings": ["specific learning 1", "learning 2", "learning 3"],
  "recommendations": ["recommendation for future runs on {ticker}", ""]
}}
"""

        self.log("Generating audit report with GPT-4o...")
        raw = self.chat(system, user)

        try:
            clean = raw.strip().strip("```json").strip("```").strip()
            data = json.loads(clean)
            report = AuditReport(
                period=datetime.now().strftime("%Y-%m-%d"),
                strategies_evaluated=data.get("strategies_evaluated", 1),
                win_rate=float(data.get("win_rate", 0)),
                avg_sharpe=float(data.get("avg_sharpe", 0)),
                learnings=data.get("learnings", []),
                recommendations=data.get("recommendations", []),
            )
        except Exception as e:
            self.log(f"Audit JSON parse error: {e}", level="warning")
            report = AuditReport(
                period=datetime.now().strftime("%Y-%m-%d"),
                learnings=["Parse error in audit agent"],
                recommendations=["Review agent logs for details"],
            )

        # Write learnings to long-term memory
        learning_text = f"Audit {report.period} [{ticker}]: " + " | ".join(report.learnings)
        self.memory.save(ticker, learning_text, {"type": "audit", "date": report.period})

        # Also seed research analyst memory with recommendations
        if report.recommendations:
            ra_mem = self._all_memories["research_analyst"]
            ra_mem.save(
                ticker,
                f"Recommendations from audit {report.period}: " + " | ".join(report.recommendations),
                {"type": "recommendation"},
            )

        self.log(
            f"✅ Audit complete: {report.strategies_evaluated} strategies, "
            f"sharpe={report.avg_sharpe:.2f}, win_rate={report.win_rate:.0%}",
            level="success",
        )
        self.log(f"Learnings: {'; '.join(report.learnings[:2])}", level="info")

        return {"audit_report": report}
