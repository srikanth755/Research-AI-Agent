"""
memory/short_term.py
Short-term memory for the research agent.
Stores the current reasoning steps, observations, and scratchpad
as an in-memory buffer. In LangGraph, this is complemented by the
state's `messages` list, but this module provides a structured
scratchpad for non-message data (plans, intermediate results, etc.).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class MemoryEntry:
    """A single entry in short-term memory."""
    content: str
    entry_type: str  # "plan", "observation", "thought", "tool_result"
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: dict = field(default_factory=dict)


class ShortTermMemory:
    """
    In-memory buffer for the agent's current reasoning session.
    Stores plans, observations, thoughts, and tool results.
    Cleared between research sessions.
    """

    def __init__(self, max_entries: int = 100):
        self._entries: list[MemoryEntry] = []
        self._max_entries = max_entries

    def add(self, content: str, entry_type: str = "observation", metadata: dict | None = None) -> None:
        """Add an entry to short-term memory."""
        entry = MemoryEntry(
            content=content,
            entry_type=entry_type,
            metadata=metadata or {},
        )
        self._entries.append(entry)

        # Evict oldest entries if over limit
        if len(self._entries) > self._max_entries:
            self._entries = self._entries[-self._max_entries:]

    def get_all(self) -> list[MemoryEntry]:
        """Return all entries."""
        return list(self._entries)

    def get_by_type(self, entry_type: str) -> list[MemoryEntry]:
        """Return entries filtered by type."""
        return [e for e in self._entries if e.entry_type == entry_type]

    def get_recent(self, n: int = 5) -> list[MemoryEntry]:
        """Return the most recent N entries."""
        return self._entries[-n:]

    def to_text(self, entry_type: str | None = None) -> str:
        """Concatenate entries into a single text string for LLM context."""
        entries = self.get_by_type(entry_type) if entry_type else self._entries
        return "\n\n".join(
            f"[{e.entry_type.upper()}] {e.content}" for e in entries
        )

    def clear(self) -> None:
        """Clear all entries."""
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"ShortTermMemory(entries={len(self._entries)}, max={self._max_entries})"
