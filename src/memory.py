"""Three-part conversational memory: buffer with token guard, key facts, and vector recall."""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from src.rag import cosine_sim
from src.text import embed_texts

MAX_CONTEXT_TOKENS = 150

_NAME_RE = re.compile(r"\b(?:my name is|i am)\s+([A-Za-z]+)", re.IGNORECASE)
_CITY_RE = re.compile(r"\bfrom\s+([A-Za-z]+)", re.IGNORECASE)
_ORDER_ID_RE = re.compile(r"\b(ORD\d{6})\b")

_NON_NAME_WORDS = {
    "a", "an", "also", "asking", "calling", "checking", "disappointed",
    "getting", "having", "here", "looking", "not", "reporting", "sorry",
    "still", "trying", "unable", "very", "waiting", "writing",
}
_NON_CITY_WORDS = {
    "a", "an", "my", "the", "this", "that", "our", "your", "his", "her",
    "cancelled", "canceled", "ordered", "account", "bag", "last", "turn",
}


class Memory:
    """Session memory holding bounded turn buffer, key facts, and semantic vector memory."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS) -> None:
        self.max_context_tokens = max_context_tokens
        self.buffer: list[dict[str, str]] = []
        self.facts: dict[str, Any] = {}
        self.vector_entries: list[dict[str, Any]] = []
        self._user_turn_count = 0

    def update_facts(self, text: str) -> None:
        """Extract name, city, and last valid order ID from a user message."""
        name_match = _NAME_RE.search(text)
        if name_match:
            cand = name_match.group(1)
            if cand.lower() not in _NON_NAME_WORDS:
                self.facts["name"] = cand

        city_match = _CITY_RE.search(text)
        if city_match:
            cand = city_match.group(1)
            if cand.lower() not in _NON_CITY_WORDS:
                self.facts["city"] = cand

        oid_match = _ORDER_ID_RE.search(text)
        if oid_match:
            self.facts["last_order_id"] = oid_match.group(1)

    def get_fact(self, key: str, default: Any = None) -> Any:
        """Read a remembered key fact safely via dict.get()."""
        return self.facts.get(key, default)

    def add_user_turn(self, text: str) -> int:
        """Record a user turn in buffer, update key facts, and store its MiniLM embedding."""
        self._user_turn_count += 1
        self.buffer.append({"role": "user", "text": text})
        self.update_facts(text)
        vec = embed_texts([text])[0]
        self.vector_entries.append(
            {
                "turn": self._user_turn_count,
                "text": text,
                "vector": np.asarray(vec, dtype=np.float64),
            }
        )
        return self._user_turn_count

    def add_ai_turn(self, text: str) -> None:
        """Record an AI response in the conversation buffer."""
        self.buffer.append({"role": "AI", "text": text})

    def recall(
        self,
        query: str,
        k: int = 2,
        exclude_turn: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return the top k most similar past user turns by cosine similarity."""
        if not self.vector_entries:
            return []
        q_vec = embed_texts([query])[0]
        scored = []
        for entry in self.vector_entries:
            if exclude_turn is not None and entry["turn"] == exclude_turn:
                continue
            scored.append(
                {
                    "turn": int(entry["turn"]),
                    "text": str(entry["text"]),
                    "score": float(cosine_sim(q_vec, entry["vector"])),
                }
            )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self) -> list[dict[str, str]]:
        """Return the most recent turns fitting within MAX_CONTEXT_TOKENS (whitespace words)."""
        kept: list[dict[str, str]] = []
        tokens_used = 0
        for turn in reversed(self.buffer):
            turn_tokens = len(turn["text"].split())
            if tokens_used + turn_tokens > self.max_context_tokens:
                break
            kept.append(turn)
            tokens_used += turn_tokens
        kept.reverse()
        return kept

    def buffer_stats(self) -> dict[str, Any]:
        """Summarize total buffer words vs kept buffer-view words and drop flag."""
        view = self.history_for_prompt()
        view_tokens = sum(len(t["text"].split()) for t in view)
        total_tokens = sum(len(t["text"].split()) for t in self.buffer)
        return {
            "total_turns": len(self.buffer),
            "kept_turns": len(view),
            "dropped_older": len(view) < len(self.buffer),
            "view_tokens": view_tokens,
            "total_tokens": total_tokens,
        }
