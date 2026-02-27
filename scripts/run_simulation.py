"""
CLI entry point for the QuantMind simulation.
Runs the full 7-agent LangGraph pipeline and writes state to the dashboard store.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import shelve
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from quantmind.graph.hedge_fund_graph import run_simulation

console = Console()
STATE_DB = ".dashboard_state.db"


def _write_state(key: str, value) -> None:
    with shelve.open(STATE_DB) as db:
        db[key] = value


def _to_dict(obj) -> dict:
    """Recursively convert dataclasses to dicts for shelve serialization."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, list):
        return [_to_dict(i) for i in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    return obj


def main():
    parser = argparse.ArgumentParser(description="QuantMind Simulation CLI")
    parser.add_argument("--ticker", default="AAPL", help="Stock ticker symbol")
    parser.add_argument("--timeframe", default="2y", help="Historical data window (e.g. 1y, 2y)")
    parser.add_argument("--dashboard-mode", action="store_true",
                        help="Write results to dashboard state store")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    ticker = args.ticker.upper()

    console.print(Panel.fit(
        f"[bold cyan]QuantMind AI Hedge Fund[/bold cyan]\n"
        f"Starting simulation for [bold yellow]{ticker}[/bold yellow]",
        border_style="cyan",
    ))

    if args.dashboard_mode:
        _write_state("status", "running")
        _write_state("ticker", ticker)
        _write_state("agent_logs", [])

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task(f"Running 7-agent pipeline for {ticker}...", total=None)
            final_state = run_simulation(ticker, args.timeframe)
            progress.update(task, description="✅ Pipeline complete!")

        # ── Print results ──────────────────────────────────────────────────────
        console.rule("[bold green]Simulation Results")

        # Thesis
        thesis = final_state.get("thesis")
        if thesis:
            console.print(Panel(
                f"[bold]Direction:[/bold] {thesis.direction.upper()}\n"
                f"[bold]Confidence:[/bold] {thesis.confidence_score:.0%}\n"
                f"[bold]Rationale:[/bold] {thesis.rationale}\n"
                f"[bold]Time Horizon:[/bold] {thesis.time_horizon}",
                title="🔬 Investment Thesis",
                border_style="blue",
            ))

        # Signal
        signal = final_state.get("quant_signal")
        if signal:
            console.print(Panel(
                f"[bold]Signal Type:[/bold] {signal.signal_type}\n"
                f"[bold]Parameters:[/bold] {signal.parameters}\n"
                f"[bold]Description:[/bold] {signal.description}",
                title="📐 Quant Signal",
                border_style="magenta",
            ))

        # Backtest
        bt = final_state.get("backtest_result")
        if bt:
            tbl = Table(title="⏱️ Backtest Results", border_style="yellow")
            tbl.add_column("Metric", style="cyan")
            tbl.add_column("Value")
            metrics = [
                ("Sharpe Ratio", f"{bt.sharpe_ratio:.3f}"),
                ("Max Drawdown", f"{bt.max_drawdown:.2%}"),
                ("Calmar Ratio", f"{bt.calmar_ratio:.3f}"),
                ("Total Return", f"{bt.total_return:.2%}"),
                ("Win Rate", f"{bt.win_rate:.2%}"),
                ("Num Trades", str(bt.num_trades)),
                ("In-Sample Sharpe", f"{bt.in_sample_sharpe:.3f}"),
                ("OOS Sharpe", f"{bt.out_of_sample_sharpe:.3f}"),
                ("PASSED", "✅ YES" if bt.passed else f"❌ NO — {bt.failure_reason}"),
            ]
            for m, v in metrics:
                tbl.add_row(m, v)
            console.print(tbl)

        # Risk
        risk = final_state.get("risk_assessment")
        if risk:
            decision = "✅ APPROVED" if risk.approved else "❌ REJECTED"
            console.print(Panel(
                f"[bold]Decision:[/bold] {decision}\n"
                f"[bold]Position Size:[/bold] {risk.position_size_pct:.1f}%\n"
                f"[bold]VaR (95%):[/bold] ${risk.var_95:,.0f}\n"
                f"[bold]Portfolio Corr:[/bold] {risk.portfolio_correlation:.2f}\n"
                f"[bold]Commentary:[/bold] {risk.commentary}",
                title="🛡️ Risk Assessment",
                border_style="red" if not risk.approved else "green",
            ))

        # Audit
        audit = final_state.get("audit_report")
        if audit:
            console.print(Panel(
                "\n".join(f"• {l}" for l in audit.learnings),
                title="🔍 Audit Learnings",
                border_style="cyan",
            ))

        # Write to dashboard state
        if args.dashboard_mode:
            logs = [_to_dict(l) for l in (final_state.get("agent_logs") or [])]
            _write_state("agent_logs", logs)
            _write_state("backtest_result", _to_dict(bt) if bt else None)
            _write_state("risk_assessment", _to_dict(risk) if risk else None)
            _write_state("portfolio_state", _to_dict(final_state.get("portfolio_state")) if final_state.get("portfolio_state") else None)
            _write_state("audit_report", _to_dict(audit) if audit else None)
            _write_state("awaiting_cio", final_state.get("awaiting_cio_approval", False))
            _write_state("status", "done")

        console.print("\n[bold green]✅ Simulation complete![/bold green]")

    except Exception as e:
        console.print(f"\n[bold red]❌ Simulation failed: {e}[/bold red]")
        if args.dashboard_mode:
            _write_state("status", "error")
        raise


if __name__ == "__main__":
    main()
