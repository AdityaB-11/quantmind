"""
Base agent class — provides logging, memory access, and a standard invoke pattern.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from quantmind.config import get_llm
from quantmind.memory.vector_store import AgentMemory
from quantmind.state import AgentMessage, HedgeFundState

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Abstract base for all QuantMind agents.

    Subclasses implement `run(state)` and call `self.log(...)` to emit
    messages that appear on the dashboard feed.
    """

    name: str = "base"

    def __init__(self):
        self.llm = get_llm()
        self.memory = AgentMemory(self.name)
        self._pending_logs: list[AgentMessage] = []

    # ── Public Interface ─────────────────────────────────────────────────────────

    def __call__(self, state: HedgeFundState) -> dict[str, Any]:
        """LangGraph node entrypoint."""
        self._pending_logs = []
        try:
            self.log(f"Starting {self.name}...", level="info")
            result = self.run(state)
            result.setdefault("agent_logs", [])
            result["agent_logs"] = self._pending_logs + result["agent_logs"]
            return result
        except Exception as e:
            self.log(f"Error in {self.name}: {e}", level="error")
            return {
                "last_error": str(e),
                "agent_logs": self._pending_logs,
            }

    @abstractmethod
    def run(self, state: HedgeFundState) -> dict[str, Any]:
        """Execute agent logic. Must return a dict of state updates."""
        ...

    # ── Logging Helper ───────────────────────────────────────────────────────────

    def log(self, message: str, level: str = "info") -> None:
        """Append a log entry (shown on the Streamlit dashboard feed)."""
        entry = AgentMessage(
            agent=self.name,
            level=level,
            message=message,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self._pending_logs.append(entry)
        log_fn = getattr(logger, level if level in ("info", "warning", "error") else "info")
        log_fn(f"[{self.name.upper()}] {message}")

    # ── LLM Helpers ─────────────────────────────────────────────────────────────

    def chat(self, system: str, user: str) -> str:
        """Simple single-turn LLM call."""
        from langchain_core.messages import HumanMessage, SystemMessage
        response = self.llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return response.content.strip()
