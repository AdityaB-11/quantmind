"""
ChromaDB vector store wrapper for agent long-term memory.

Each agent has its own collection. Strategies and learnings are embedded
and stored so agents can recall past approaches and outcomes.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Optional

import chromadb
from chromadb.utils import embedding_functions

from quantmind.config import CHROMA_PERSIST_DIR, OPENAI_API_KEY


def _get_embedding_fn():
    return embedding_functions.OpenAIEmbeddingFunction(
        api_key=OPENAI_API_KEY,
        model_name="text-embedding-3-small",
    )


def _get_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)


class AgentMemory:
    """
    Persistent semantic memory for a single agent.

    Usage::

        mem = AgentMemory("research_analyst")
        mem.save("AAPL", "long thesis: strong iPhone cycle", {"outcome": "win"})
        results = mem.recall("iPhone demand thesis", n=3)
    """

    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self._client = _get_client()
        self._ef = _get_embedding_fn()
        self._collection = self._client.get_or_create_collection(
            name=agent_name,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Write ───────────────────────────────────────────────────────────────────

    def save(
        self,
        ticker: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Embed `content` and store with metadata. Returns the doc ID."""
        doc_id = str(uuid.uuid4())
        meta = {"ticker": ticker, **(metadata or {})}
        # Chroma requires metadata values to be str | int | float | bool
        meta = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in meta.items()}
        self._collection.add(
            ids=[doc_id],
            documents=[content],
            metadatas=[meta],
        )
        return doc_id

    def save_strategy_outcome(
        self,
        ticker: str,
        strategy_description: str,
        signal_type: str,
        sharpe: float,
        passed: bool,
        failure_reason: str = "",
    ) -> str:
        """Convenience method for backtester outcomes."""
        content = (
            f"Ticker: {ticker}\nSignal: {signal_type}\nStrategy: {strategy_description}\n"
            f"Sharpe: {sharpe:.2f}\nPassed: {passed}\nFailure: {failure_reason}"
        )
        return self.save(
            ticker,
            content,
            {
                "signal_type": signal_type,
                "sharpe": sharpe,
                "passed": str(passed),
                "failure_reason": failure_reason,
            },
        )

    # ── Read ────────────────────────────────────────────────────────────────────

    def recall(
        self,
        query: str,
        n: int = 5,
        ticker_filter: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Semantic search. Returns list of {content, metadata, distance}."""
        where = {"ticker": ticker_filter} if ticker_filter else None
        results = self._collection.query(
            query_texts=[query],
            n_results=min(n, max(1, self._collection.count())),
            where=where,
        )
        if not results["documents"] or not results["documents"][0]:
            return []
        return [
            {
                "content": doc,
                "metadata": meta,
                "distance": dist,
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    def count(self) -> int:
        return self._collection.count()
