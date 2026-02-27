"""
Agent 6: Portfolio Manager / Trader
Aggregates approved strategies and executes paper trades via Alpaca.
"""

from __future__ import annotations

from quantmind.agents.base import BaseAgent
from quantmind.state import HedgeFundState, PortfolioState
from quantmind.tools.alpaca_tools import get_portfolio_snapshot, submit_market_order


class PortfolioManagerAgent(BaseAgent):
    name = "portfolio_manager"

    def run(self, state: HedgeFundState) -> dict:
        ticker = state["ticker"]
        risk = state.get("risk_assessment")
        thesis = state.get("thesis")
        cio_decision = state.get("cio_decision")

        # Check CIO gate if applicable
        if state.get("awaiting_cio_approval"):
            if cio_decision != "approved":
                self.log("Awaiting CIO approval — trade not executed.", level="warning")
                port = get_portfolio_snapshot()
                return {"portfolio_state": PortfolioState(**_port_to_dataclass(port))}

        if not risk or not risk.approved:
            self.log("Risk not approved — no trade executed.", level="warning")
            port = get_portfolio_snapshot()
            return {"portfolio_state": PortfolioState(**_port_to_dataclass(port))}

        direction = thesis.direction if thesis else "long"
        size_pct = risk.position_size_pct / 100

        # Get current portfolio to calculate dollar amount
        port = get_portfolio_snapshot()
        equity = port.get("equity", 100_000)
        current_price = state.get("quant_signal") and state["quant_signal"].statistical_tests.get("current_price", 100)

        if not current_price:
            self.log("Could not determine current price — skipping trade.", level="warning")
            return {"portfolio_state": PortfolioState(**_port_to_dataclass(port))}

        dollar_amount = equity * size_pct
        shares = max(1, int(dollar_amount / current_price))
        side = "buy" if direction == "long" else "sell"

        self.log(
            f"Executing {side.upper()} {shares} shares of {ticker} "
            f"@ ~${current_price:.2f} (${dollar_amount:,.0f}, {size_pct:.1%} of portfolio)..."
        )

        order_result = submit_market_order(ticker, shares, side)

        if order_result.get("status") in ("submitted", "mock"):
            self.log(
                f"✅ Order {'submitted' if order_result['status'] == 'submitted' else 'simulated (mock)'}: "
                f"{side.upper()} {shares}x {ticker}",
                level="success",
            )
        else:
            self.log(f"Order failed: {order_result.get('error')}", level="error")

        # Refresh portfolio state
        updated_port = get_portfolio_snapshot()
        ps = PortfolioState(
            equity=updated_port.get("equity", equity),
            cash=updated_port.get("cash", 0),
            positions=updated_port.get("positions", []),
            open_orders=updated_port.get("open_orders", []),
            last_trade=order_result,
        )
        return {"portfolio_state": ps}


def _port_to_dataclass(port: dict) -> dict:
    return {
        "equity": port.get("equity", 0),
        "cash": port.get("cash", 0),
        "positions": port.get("positions", []),
        "open_orders": port.get("open_orders", []),
        "last_trade": None,
    }
