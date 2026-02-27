"""
QuantMind Streamlit Dashboard
Real-time monitoring of agent activity, portfolio metrics, and CIO approval panel.
"""

from __future__ import annotations

import shelve
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Page Config ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="QuantMind | AI Hedge Fund",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .main { background: #0a0e1a; }

  /* Hero banner */
  .qm-hero {
    background: linear-gradient(135deg, #1a1f3c 0%, #0f172a 60%, #111827 100%);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 16px;
  }
  .qm-hero h1 { margin: 0; font-size: 2rem; font-weight: 700;
    background: linear-gradient(90deg, #818cf8, #34d399);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  .qm-hero p { margin: 4px 0 0; color: #94a3b8; font-size: 0.9rem; }

  /* Metric cards */
  .metric-card {
    background: #141928;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 20px;
    height: 100%;
  }
  .metric-card .label { font-size: 0.75rem; color: #64748b; font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em; }
  .metric-card .value { font-size: 1.8rem; font-weight: 700; color: #f1f5f9; margin-top: 4px; }
  .metric-card .delta { font-size: 0.8rem; margin-top: 2px; }
  .delta-pos { color: #34d399; }
  .delta-neg { color: #f87171; }

  /* Agent log entries */
  .log-entry { border-radius: 8px; padding: 10px 14px; margin-bottom: 6px; font-size: 0.85rem; border-left: 3px solid; }
  .log-info    { background: rgba(99,102,241,0.08);  border-color: #6366f1; color: #c7d2fe; }
  .log-success { background: rgba(52,211,153,0.08);  border-color: #34d399; color: #a7f3d0; }
  .log-warning { background: rgba(251,191,36,0.08);  border-color: #fbbf24; color: #fde68a; }
  .log-error   { background: rgba(248,113,113,0.08); border-color: #f87171; color: #fca5a5; }

  /* Agent badge */
  .agent-badge {
    display: inline-block;
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 0.7rem;
    font-weight: 600;
    color: #818cf8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-right: 8px;
  }

  /* Positions table */
  .positions-table th { color: #64748b !important; font-size: 0.75rem !important; }
  .positions-table td { color: #e2e8f0 !important; font-size: 0.85rem !important; }

  /* CIO panel */
  .cio-panel {
    background: linear-gradient(135deg, rgba(251,191,36,0.08), rgba(234,88,12,0.05));
    border: 1px solid rgba(251,191,36,0.3);
    border-radius: 12px;
    padding: 20px;
  }
  .cio-title { font-size: 1rem; font-weight: 600; color: #fbbf24; margin-bottom: 12px; }

  /* Status pill */
  .status-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
  }
  .pill-running { background: rgba(99,102,241,0.2); color: #818cf8; border: 1px solid rgba(99,102,241,0.4); }
  .pill-done    { background: rgba(52,211,153,0.2); color: #34d399; border: 1px solid rgba(52,211,153,0.4); }
  .pill-waiting { background: rgba(251,191,36,0.2); color: #fbbf24; border: 1px solid rgba(251,191,36,0.4); }
</style>
""", unsafe_allow_html=True)

# ── State Store (shared between dashboard and simulation process) ─────────────────
STATE_DB = ".dashboard_state.db"


def read_state() -> dict:
    try:
        with shelve.open(STATE_DB) as db:
            return dict(db)
    except Exception:
        return {}


def write_state(key: str, value) -> None:
    with shelve.open(STATE_DB) as db:
        db[key] = value


# ── Hero ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="qm-hero">
  <span style="font-size:3rem;">🧠</span>
  <div>
    <h1>QuantMind</h1>
    <p>Multi-Agent AI Hedge Fund Simulation · Powered by LangGraph + GPT-4o</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Simulation Control")
    ticker = st.text_input("Ticker Symbol", value="AAPL", placeholder="e.g. TSLA, MSFT")
    timeframe = st.selectbox("Data Timeframe", ["2y", "1y", "3y"], index=0)

    st.markdown("---")

    run_btn = st.button("🚀 Run Simulation", use_container_width=True, type="primary")
    st.caption("Runs the full 7-agent pipeline asynchronously.")

    st.markdown("---")
    st.markdown("### 📊 Graph Legend")
    st.markdown("""
    - 🔬 **Research Analyst** — RAG + thesis
    - 📐 **Quant Analyst** — signals + stats
    - 🛠️ **Strategy Builder** — code-gen
    - ⏱️ **Backtester** — vectorbt
    - 🛡️ **Risk Manager** — VaR + Kelly
    - 💼 **Portfolio Manager** — Alpaca
    - 🔍 **Auditor** — feedback loop
    """)

    st.markdown("---")
    auto_refresh = st.checkbox("Auto-refresh (5s)", value=True)

# ── Launch simulation in background ──────────────────────────────────────────────
if run_btn:
    write_state("status", "running")
    write_state("ticker", ticker.upper())
    write_state("agent_logs", [])
    write_state("backtest_result", None)
    write_state("risk_assessment", None)
    write_state("portfolio_state", None)
    write_state("audit_report", None)
    write_state("awaiting_cio", False)
    write_state("cio_decision", None)

    import subprocess, sys
    subprocess.Popen(
        [sys.executable, "scripts/run_simulation.py", "--ticker", ticker.upper(),
         "--timeframe", timeframe, "--dashboard-mode"],
        cwd=Path(__file__).parent.parent.parent,
    )
    st.toast(f"🚀 Simulation started for {ticker.upper()}!", icon="🧠")

# ── Load state ────────────────────────────────────────────────────────────────────
s = read_state()
sim_ticker = s.get("ticker", ticker.upper())
sim_status = s.get("status", "idle")
agent_logs = s.get("agent_logs", [])
backtest = s.get("backtest_result")
risk = s.get("risk_assessment")
portfolio = s.get("portfolio_state")
audit = s.get("audit_report")
awaiting_cio = s.get("awaiting_cio", False)

# Status pill
status_map = {
    "idle": ("pill-done", "Idle"),
    "running": ("pill-running", "⚙️ Running"),
    "done": ("pill-done", "✅ Complete"),
    "error": ("pill-waiting", "⚠️ Error"),
    "waiting_cio": ("pill-waiting", "👔 Awaiting CIO"),
}
pill_cls, pill_label = status_map.get(sim_status, ("pill-done", sim_status))
st.markdown(
    f"**Simulation:** `{sim_ticker}` &nbsp; "
    f"<span class='status-pill {pill_cls}'>{pill_label}</span>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["🤖 Agent Activity", "📈 Portfolio", "📊 Metrics", "👔 CIO Panel"])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1: Agent Activity Feed
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("#### Live Agent Log")

    if not agent_logs:
        st.markdown("""
        <div style="text-align:center; color:#475569; padding:60px 0;">
          <p style="font-size:3rem">🤖</p>
          <p>No activity yet. Run a simulation to see agents in action.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        for log in reversed(agent_logs[-60:]):
            agent_name = log.get("agent", "unknown") if isinstance(log, dict) else log.agent
            level = log.get("level", "info") if isinstance(log, dict) else log.level
            message = log.get("message", "") if isinstance(log, dict) else log.message
            ts = log.get("timestamp", "") if isinstance(log, dict) else log.timestamp

            ts_short = ts[11:19] if len(ts) > 19 else ts
            st.markdown(
                f"""<div class="log-entry log-{level}">
  <span class="agent-badge">{agent_name.replace('_', ' ')}</span>
  <span style="color:#64748b;font-size:0.75rem;">{ts_short}</span><br/>
  {message}
</div>""",
                unsafe_allow_html=True,
            )


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2: Portfolio
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    equity = portfolio.get("equity", 100_000) if portfolio else 100_000
    cash = portfolio.get("cash", 100_000) if portfolio else 100_000
    positions = portfolio.get("positions", []) if portfolio else []

    col1, col2, col3 = st.columns(3)
    metrics = [
        ("Total Equity", f"${equity:,.0f}", ""),
        ("Cash Available", f"${cash:,.0f}", ""),
        ("Open Positions", str(len(positions)), ""),
    ]
    for col, (label, val, delta) in zip([col1, col2, col3], metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
              <div class="label">{label}</div>
              <div class="value">{val}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("#### Open Positions")
    if positions:
        df_pos = pd.DataFrame(positions)
        df_pos["unrealized_pl"] = df_pos.get("unrealized_pl", 0)
        st.dataframe(
            df_pos[["symbol", "qty", "avg_entry", "current_price", "unrealized_pl", "side"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No open positions.")

    # Equity curve from backtest
    if backtest and backtest.get("equity_curve"):
        ec = backtest["equity_curve"]
        df_eq = pd.DataFrame({"Portfolio Value": ec})
        fig = px.area(
            df_eq, y="Portfolio Value",
            title=f"{sim_ticker} Strategy Equity Curve",
            color_discrete_sequence=["#818cf8"],
            template="plotly_dark",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            title_font_size=14,
            margin=dict(l=0, r=0, t=40, b=0),
        )
        fig.update_traces(fillcolor="rgba(99,102,241,0.15)", line_width=2)
        st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3: Metrics
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    if not backtest:
        st.info("Run a simulation to see strategy metrics.")
    else:
        sharpe = backtest.get("sharpe_ratio", 0)
        dd = backtest.get("max_drawdown", 0)
        calmar = backtest.get("calmar_ratio", 0)
        total_ret = backtest.get("total_return", 0)
        win_rate = backtest.get("win_rate", 0)
        num_trades = backtest.get("num_trades", 0)

        col1, col2, col3 = st.columns(3)
        with col1:
            color = "#34d399" if sharpe > 1 else "#fbbf24" if sharpe > 0.5 else "#f87171"
            st.markdown(f"""<div class="metric-card">
              <div class="label">Sharpe Ratio</div>
              <div class="value" style="color:{color}">{sharpe:.2f}</div>
              <div class="delta">{'✅ Strong' if sharpe > 1 else '⚠️ Marginal' if sharpe > 0.5 else '❌ Weak'}</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            color = "#34d399" if abs(dd) < 0.1 else "#fbbf24" if abs(dd) < 0.2 else "#f87171"
            st.markdown(f"""<div class="metric-card">
              <div class="label">Max Drawdown</div>
              <div class="value" style="color:{color}">{dd:.1%}</div>
              <div class="delta">{'✅ Low' if abs(dd) < 0.1 else '⚠️ Moderate' if abs(dd) < 0.2 else '❌ High'}</div>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""<div class="metric-card">
              <div class="label">Calmar Ratio</div>
              <div class="value">{calmar:.2f}</div>
              <div class="delta">Return / Max DD</div>
            </div>""", unsafe_allow_html=True)

        col4, col5, col6 = st.columns(3)
        with col4:
            ret_color = "#34d399" if total_ret > 0 else "#f87171"
            st.markdown(f"""<div class="metric-card">
              <div class="label">Total Return</div>
              <div class="value" style="color:{ret_color}">{total_ret:.1%}</div>
            </div>""", unsafe_allow_html=True)
        with col5:
            st.markdown(f"""<div class="metric-card">
              <div class="label">Win Rate</div>
              <div class="value">{win_rate:.1%}</div>
            </div>""", unsafe_allow_html=True)
        with col6:
            st.markdown(f"""<div class="metric-card">
              <div class="label">Total Trades</div>
              <div class="value">{num_trades}</div>
            </div>""", unsafe_allow_html=True)

        # Walk-forward comparison
        is_sharpe = backtest.get("in_sample_sharpe", 0)
        oos_sharpe = backtest.get("out_of_sample_sharpe", 0)
        if is_sharpe or oos_sharpe:
            st.markdown("#### Walk-Forward Validation")
            fig = go.Figure(go.Bar(
                x=["In-Sample Sharpe", "Out-of-Sample Sharpe"],
                y=[is_sharpe, oos_sharpe],
                marker_color=["#818cf8", "#34d399" if oos_sharpe >= 0 else "#f87171"],
            ))
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                height=250,
                margin=dict(l=0, r=0, t=20, b=0),
            )
            st.plotly_chart(fig, use_container_width=True)
            if oos_sharpe < is_sharpe * 0.5:
                st.warning("⚠️ Potential overfitting: OOS Sharpe significantly below IS Sharpe")

        # Risk metrics
        if risk:
            st.markdown("#### Risk Assessment")
            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                st.markdown(f"""<div class="metric-card">
                  <div class="label">VaR (95%, 1-day)</div>
                  <div class="value">${risk.get('var_95', 0):,.0f}</div>
                </div>""", unsafe_allow_html=True)
            with rc2:
                corr = risk.get("portfolio_correlation", 0)
                corr_color = "#f87171" if corr > 0.7 else "#fbbf24" if corr > 0.4 else "#34d399"
                st.markdown(f"""<div class="metric-card">
                  <div class="label">Portfolio Correlation</div>
                  <div class="value" style="color:{corr_color}">{corr:.2f}</div>
                </div>""", unsafe_allow_html=True)
            with rc3:
                st.markdown(f"""<div class="metric-card">
                  <div class="label">Position Size (Kelly)</div>
                  <div class="value">{risk.get('position_size_pct', 0):.1f}%</div>
                </div>""", unsafe_allow_html=True)

            if risk.get("commentary"):
                st.markdown(f"""
                <div style="background:rgba(99,102,241,0.08);border-radius:10px;padding:14px 18px;margin-top:12px;
                            border-left:3px solid #6366f1;color:#c7d2fe;font-size:0.85rem;">
                  💬 <strong>Risk Commentary:</strong> {risk['commentary']}
                </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 4: CIO Panel (Human-in-the-Loop)
# ════════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("#### 👔 Chief Investment Officer Override Panel")
    st.caption("Approve or reject agent decisions that require human judgment.")

    if awaiting_cio:
        st.markdown(f"""
        <div class="cio-panel">
          <div class="cio-title">⚠️ Decision Required: {sim_ticker} Strategy</div>
          <p style="color:#cbd5e1;font-size:0.9rem;">
            The Risk Manager has flagged this strategy for CIO review before execution.
            Please review the metrics below and approve or reject.
          </p>
        </div>
        """, unsafe_allow_html=True)

        if risk:
            st.markdown(f"""
            **Strategy Summary:**
            - Sharpe Ratio: `{backtest.get('sharpe_ratio', 0):.2f}` | Max DD: `{backtest.get('max_drawdown', 0):.1%}`
            - VaR(95%): `${risk.get('var_95', 0):,.0f}` | Portfolio Corr: `{risk.get('portfolio_correlation', 0):.2f}`
            - Rejection Reason: `{risk.get('rejection_reason', 'High VaR threshold crossed')}`
            """)

        col_a, col_r = st.columns(2)
        with col_a:
            comment = st.text_area("CIO Comment (optional)", placeholder="Approve with reduced sizing...")
            if st.button("✅ Approve Strategy", type="primary", use_container_width=True):
                write_state("cio_decision", "approved")
                write_state("cio_comment", comment)
                write_state("awaiting_cio", False)
                st.success("✅ Strategy approved! Portfolio manager will execute.")
                st.rerun()
        with col_r:
            st.markdown("<br/>", unsafe_allow_html=True)
            if st.button("❌ Reject Strategy", use_container_width=True):
                write_state("cio_decision", "rejected")
                write_state("awaiting_cio", False)
                st.warning("Strategy rejected. Sending to auditor for logging.")
                st.rerun()
    else:
        if sim_status == "idle":
            st.info("No simulation running. Start one to enable the CIO panel.")
        else:
            st.markdown("""
            <div style="text-align:center;color:#475569;padding:40px;">
              <p style="font-size:2rem">✅</p>
              <p>No pending decisions. The Risk Manager is handling assessment autonomously.</p>
            </div>
            """, unsafe_allow_html=True)

        # Audit report
        if audit:
            st.markdown("#### 📋 Latest Audit Report")
            st.markdown(f"""
            **Period:** {audit.get('period', 'N/A')} | **Strategies Evaluated:** {audit.get('strategies_evaluated', 0)}
            **Avg Sharpe:** {audit.get('avg_sharpe', 0):.2f} | **Win Rate:** {audit.get('win_rate', 0):.0%}
            """)
            if audit.get("learnings"):
                st.markdown("**Learnings:**")
                for l in audit["learnings"]:
                    st.markdown(f"- {l}")
            if audit.get("recommendations"):
                st.markdown("**Recommendations for next run:**")
                for r in audit["recommendations"]:
                    st.markdown(f"- {r}")

# ── Auto-refresh ──────────────────────────────────────────────────────────────────
if auto_refresh and sim_status == "running":
    time.sleep(5)
    st.rerun()
