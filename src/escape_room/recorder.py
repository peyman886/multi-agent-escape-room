"""Append-only event log of one episode (one dict per event; written as JSONL by the experiment runner).

Events are also pushed to an optional listener, which is how the web demo streams an episode live.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from escape_room.llm import TokenBudget

type Event = dict[str, Any]
type Listener = Callable[[Event], None]


class EpisodeRecorder:
    def __init__(self, run_id: str, budget: TokenBudget, listener: Listener | None = None) -> None:
        self.run_id = run_id
        self.events: list[Event] = []
        self._budget = budget
        self._listener = listener
        self._started = time.perf_counter()

    def emit(self, kind: str, step: int, **data: Any) -> Event:
        event: Event = {
            "run_id": self.run_id,
            "seq": len(self.events),
            "t": round(time.perf_counter() - self._started, 3),
            "kind": kind,
            "step": step,
            **data,
            "tokens_used": self._budget.used,
        }
        self.events.append(event)
        if self._listener is not None:
            self._listener(event)
        return event
