# QuantMind 🧠📈

**Multi-Agent AI Hedge Fund Simulation** — A production-grade system where specialized AI agents collaborate autonomously to research, trade, and evaluate strategies, mimicking the internal structure of a real quantitative hedge fund.

## Architecture

```
START
  → 🔬 Research Analyst   (RAG + GPT-4o → InvestmentThesis)
  → 📐 Quant Analyst       (ADF, Hurst, RSI, Z-score → QuantSignal)
  → 🛠️ Strategy Builder    (GPT-4o code-gen + sandbox exec)
  → ⏱️ Backtester          (vectorbt + walk-forward validation)
       ↙ [fail] ───────────(revision loop, max 3x)──────── ↗
  → 🛡️ Risk Manager        (VaR, Kelly criterion, correlation)
       ↘ [CIO required] → 👔 Human Approval Gate
  → 💼 Portfolio Manager   (Alpaca paper trading)
  → 🔍 Auditor             (write learnings → ChromaDB)
  → END
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Agent Framework | LangGraph (stateful StateGraph) |
| LLM | GPT-4o via `langchain-openai` |
| Backtesting | vectorbt |
| Broker | Alpaca paper trading API |
| Memory | ChromaDB (local persistent) |
| Data | yfinance + Polygon.io + FRED |
| Dashboard | Streamlit + Plotly |

## Setup

### 1. Install dependencies

```bash
uv sync
# or: pip install -e .
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env with your keys
```

Required keys:
- `OPENAI_API_KEY` — GPT-4o (required)
- `ALPACA_API_KEY` + `ALPACA_SECRET_KEY` — paper trading (get free at [alpaca.markets](https://alpaca.markets))
- `POLYGON_API_KEY` — news data ([polygon.io](https://polygon.io) free tier)
- `FRED_API_KEY` — macro data ([fred.stlouisfed.org](https://fred.stlouisfed.org) free)

> **Note:** The system works without Alpaca/Polygon/FRED keys — it falls back to yfinance and mock data. Only `OPENAI_API_KEY` is required to run.

### 3. Run simulation (CLI)

```bash
uv run python scripts/run_simulation.py --ticker AAPL --timeframe 2y
```

### 4. Launch dashboard

```bash
uv run streamlit run quantmind/dashboard/app.py
```

Then open [http://localhost:8501](http://localhost:8501) and use the sidebar to start a simulation.

### 5. Run tests

```bash
uv run pytest tests/ -v
```

## Project Structure

```
quantmind/
├── quantmind/
│   ├── config.py               # Settings & LLM init
│   ├── state.py                # HedgeFundState TypedDict + dataclasses
│   ├── agents/
│   │   ├── base.py             # BaseAgent (logging, memory, LLM)
│   │   ├── research_analyst.py # Agent 1: RAG thesis generation
│   │   ├── quant_analyst.py    # Agent 2: signal + stat tests
│   │   ├── strategy_builder.py # Agent 3: LLM code-gen
│   │   ├── backtester.py       # Agent 4: vectorbt + walk-forward
│   │   ├── risk_manager.py     # Agent 5: VaR, Kelly, correlation
│   │   ├── portfolio_manager.py# Agent 6: Alpaca paper trades
│   │   └── auditor.py          # Agent 7: feedback loop
│   ├── tools/
│   │   ├── market_data.py       # yfinance + Polygon.io
│   │   ├── macro_data.py        # FRED macro data
│   │   ├── code_executor.py     # Subprocess sandboxed exec
│   │   └── alpaca_tools.py      # Paper trading API
│   ├── memory/
│   │   └── vector_store.py      # ChromaDB wrapper
│   ├── graph/
│   │   └── hedge_fund_graph.py  # LangGraph StateGraph
│   └── dashboard/
│       └── app.py               # Streamlit UI
├── scripts/
│   └── run_simulation.py        # CLI entry point
└── tests/
    └── test_quantmind.py        # Unit tests
```

## Key Features

- **Multi-turn revision loops** — backtester rejects → quant agent revises (up to 3x)
- **Persistent memory** — ChromaDB stores strategy outcomes; agents recall past failures
- **Human-in-the-loop** — CIO panel lets you approve/reject flagged decisions
- **Walk-forward validation** — detects overfitting via IS vs OOS Sharpe comparison
- **Real metrics** — Sharpe, Calmar, max drawdown, VaR, Kelly position sizing
- **Paper trading** — actual Alpaca paper orders (no real money)

## CIO Override Mode

When the Risk Manager flags high VaR, the graph pauses and sets `awaiting_cio_approval=True`. The Streamlit dashboard's **CIO Panel** tab will display the pending decision. Approve or reject with free-text comments.

## Example Output

```
🔬 Investment Thesis: LONG AAPL | Confidence: 82%
   "Strong services revenue growth with AI integration catalysts..."

📐 Quant Signal: MOMENTUM | Sharpe-optimized SMA(20, 50)
   Hurst=0.58, ADF_p=0.12, RSI=58.3

⏱️ Backtest Results:
   Sharpe: 1.23 | MaxDD: -12.4% | Calmar: 2.1
   IS Sharpe: 1.3 | OOS Sharpe: 1.1 ✅ No overfitting

🛡️ Risk: APPROVED | Size: 4.2% of portfolio | VaR: $1,240

💼 Trade: BUY 42 AAPL @ $187.50 (paper)

🔍 Audit: Momentum strategies outperform for large-cap tech in rate-cut cycles
```
