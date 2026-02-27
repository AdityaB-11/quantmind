"""
Agent 1: Research Analyst
Scans news, macro data, and company fundamentals.
Uses RAG to synthesize an InvestmentThesis with a confidence score.
"""

from __future__ import annotations

import json
from dataclasses import asdict

from quantmind.agents.base import BaseAgent
from quantmind.state import HedgeFundState, InvestmentThesis
from quantmind.tools.market_data import fetch_company_info, fetch_news
from quantmind.tools.macro_data import fetch_macro_snapshot


class ResearchAnalystAgent(BaseAgent):
    name = "research_analyst"

    def run(self, state: HedgeFundState) -> dict:
        ticker = state["ticker"]
        self.log(f"Researching {ticker}...")

        # 1. Fetch data
        self.log("Fetching company info, news, and macro data...")
        company = fetch_company_info(ticker)
        news = fetch_news(ticker, limit=8)
        macro = fetch_macro_snapshot()

        # 2. Recall past theses from memory
        past_memories = self.memory.recall(f"{ticker} investment thesis", n=3, ticker_filter=ticker)
        past_context = "\n".join(m["content"] for m in past_memories) if past_memories else "No past memory."

        # 3. Synthesize news headlines
        news_text = "\n".join(
            f"- [{item['source']}] {item['title']}: {item['summary'][:150]}"
            for item in news
        ) or "No recent news available."

        # 4. Build LLM prompt
        system = """You are a senior equity research analyst at a top quant hedge fund.
Your job is to produce a structured investment thesis JSON based on company data, recent news, and macro context.
Be objective, rigorous, and cite specific data points. Output ONLY valid JSON with no extra text."""

        user = f"""
TICKER: {ticker}
COMPANY: {company['name']} | Sector: {company['sector']} | Industry: {company['industry']}
MARKET CAP: ${company.get('market_cap', 'N/A'):,}
ANALYST TARGET: {company.get('analyst_target')} | Recommendation: {company.get('recommendation')}
P/E: {company.get('pe_ratio')} | 52W Range: [{company.get('52w_low')}, {company.get('52w_high')}]

COMPANY DESCRIPTION:
{company.get('description', 'N/A')}

RECENT NEWS:
{news_text}

MACRO ENVIRONMENT:
- Fed Funds Rate: {macro.get('fed_funds_rate')}%
- CPI YoY: {macro.get('cpi_yoy')}%
- Unemployment: {macro.get('unemployment')}%
- 10Y Treasury: {macro.get('10y_treasury')}%
- Yield Curve Slope: {macro.get('yield_curve_slope')}%
- VIX: {macro.get('vix')}

PAST AGENT MEMORY (previous theses on this ticker):
{past_context}

Produce a JSON object with this exact schema:
{{
  "direction": "long" | "short" | "neutral",
  "rationale": "2-3 sentence investment case",
  "confidence_score": 0.0-1.0,
  "key_risks": ["risk1", "risk2", "risk3"],
  "time_horizon": "short" | "medium" | "long",
  "catalysts": ["catalyst1", "catalyst2"]
}}
"""

        self.log("Calling GPT-4o for thesis synthesis...")
        raw = self.chat(system, user)

        # Parse JSON response
        try:
            # Strip markdown fences if present
            clean = raw.strip().strip("```json").strip("```").strip()
            data = json.loads(clean)
            thesis = InvestmentThesis(
                ticker=ticker,
                direction=data.get("direction", "neutral"),
                rationale=data.get("rationale", ""),
                confidence_score=float(data.get("confidence_score", 0.5)),
                key_risks=data.get("key_risks", []),
                time_horizon=data.get("time_horizon", "medium"),
                catalysts=data.get("catalysts", []),
            )
        except (json.JSONDecodeError, KeyError) as e:
            self.log(f"JSON parse error: {e} — using fallback thesis", level="warning")
            thesis = InvestmentThesis(
                ticker=ticker,
                direction="neutral",
                rationale=raw[:500],
                confidence_score=0.3,
            )

        self.log(
            f"Thesis: {thesis.direction.upper()} | Confidence: {thesis.confidence_score:.0%} | {thesis.rationale[:80]}...",
            level="success",
        )

        # Save to memory for future runs
        self.memory.save(
            ticker,
            f"Thesis [{thesis.direction}] conf={thesis.confidence_score:.2f}: {thesis.rationale}",
            {"direction": thesis.direction, "confidence": thesis.confidence_score},
        )

        return {"thesis": thesis}
