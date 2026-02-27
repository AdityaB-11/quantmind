"""
Alpaca paper-trading tools — order submission, portfolio query.
"""

from __future__ import annotations

from typing import Any, Optional

from quantmind.config import ALPACA_API_KEY, ALPACA_BASE_URL, ALPACA_SECRET_KEY


def _get_client():
    if not ALPACA_API_KEY or not ALPACA_SECRET_KEY:
        return None
    try:
        from alpaca.trading.client import TradingClient  # type: ignore
        return TradingClient(ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=True)
    except ImportError:
        return None


def get_portfolio_snapshot() -> dict[str, Any]:
    """Return current equity, cash, and positions from Alpaca paper account."""
    client = _get_client()
    if client is None:
        return _mock_portfolio()

    try:
        account = client.get_account()
        positions = client.get_all_positions()
        return {
            "equity": float(account.equity),
            "cash": float(account.cash),
            "buying_power": float(account.buying_power),
            "positions": [
                {
                    "symbol": p.symbol,
                    "qty": float(p.qty),
                    "avg_entry": float(p.avg_entry_price),
                    "current_price": float(p.current_price or 0),
                    "unrealized_pl": float(p.unrealized_pl or 0),
                    "side": p.side.value,
                }
                for p in positions
            ],
        }
    except Exception as e:
        return {**_mock_portfolio(), "_error": str(e)}


def submit_market_order(
    symbol: str,
    qty: float,
    side: str,  # "buy" | "sell"
    time_in_force: str = "day",
) -> dict[str, Any]:
    """Submit a market order on Alpaca paper."""
    client = _get_client()
    if client is None:
        return {"status": "mock", "symbol": symbol, "qty": qty, "side": side}

    try:
        from alpaca.trading.requests import MarketOrderRequest  # type: ignore
        from alpaca.trading.enums import OrderSide, TimeInForce  # type: ignore

        order_side = OrderSide.BUY if side == "buy" else OrderSide.SELL
        tif = TimeInForce.DAY if time_in_force == "day" else TimeInForce.GTC

        req = MarketOrderRequest(
            symbol=symbol,
            qty=max(1, int(qty)),
            side=order_side,
            time_in_force=tif,
        )
        order = client.submit_order(req)
        return {
            "status": "submitted",
            "order_id": str(order.id),
            "symbol": symbol,
            "qty": qty,
            "side": side,
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}


def get_open_orders() -> list[dict[str, Any]]:
    """Return all open orders."""
    client = _get_client()
    if client is None:
        return []
    try:
        orders = client.get_orders()
        return [
            {
                "id": str(o.id),
                "symbol": o.symbol,
                "qty": float(o.qty or 0),
                "side": o.side.value,
                "status": o.status.value,
            }
            for o in orders
        ]
    except Exception:
        return []


def _mock_portfolio() -> dict[str, Any]:
    return {
        "equity": 100_000.0,
        "cash": 100_000.0,
        "buying_power": 200_000.0,
        "positions": [],
        "_source": "mock",
    }
