"""Provider-independent LLM interface and the per-episode token budget.

The agents only know :class:`BudgetedLLM`; whether tokens come from a local server or a remote API is decided by
the factory. Generation settings (temperature, top-p, ...) are bound into a client when it is created, so the
two systems of a pair necessarily share them.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal, Protocol

type Role = Literal["producer", "critic"]


@dataclass(frozen=True)
class ChatRequest:
    system: str
    user: str
    max_new_tokens: int
    seed: int
    prefill: str = ""  # forced start of the assistant reply (local models only)


@dataclass(frozen=True)
class Completion:
    text: str  # includes the prefill, so it can be parsed as a whole
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class LLMClient(Protocol):
    name: str

    def count_prompt_tokens(self, request: ChatRequest) -> int:
        """Exact for local models; a conservative estimate for remote APIs (the real usage is charged later)."""
        ...

    def complete(self, request: ChatRequest) -> Completion: ...

    def describe(self) -> dict[str, object]:
        """Run-manifest facts: model, device, dtype, quantization, library versions."""
        ...


class BudgetExhaustedError(RuntimeError):
    pass


@dataclass
class TokenBudget:
    """Input + output tokens of every model call in one episode (Producer, Critic, revisions; fallback is free)."""

    limit: int
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def used(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def reserve(self, prompt_tokens: int, max_new_tokens: int) -> None:
        """Refuses a call that could overflow the budget, so the limit is never crossed."""
        if self.used + prompt_tokens + max_new_tokens > self.limit:
            raise BudgetExhaustedError(
                f"budget {self.limit}: used {self.used}, next call may need {prompt_tokens + max_new_tokens}"
            )

    def charge(self, completion: Completion) -> None:
        self.prompt_tokens += completion.prompt_tokens
        self.completion_tokens += completion.completion_tokens


@dataclass
class BudgetedLLM:
    """An :class:`LLMClient` behind one episode's :class:`TokenBudget`, with per-role call counters."""

    client: LLMClient
    budget: TokenBudget
    calls: Counter[str] = field(default_factory=Counter)

    def complete(self, request: ChatRequest, role: Role) -> Completion:
        self.budget.reserve(self.client.count_prompt_tokens(request), request.max_new_tokens)
        completion = self.client.complete(request)
        self.budget.charge(completion)
        self.calls[role] += 1
        return completion


def call_seed(pair_seed: int, step: int, role: Role, attempt: int) -> int:
    """Seed of one model call. Same pair/step/role/attempt -> same seed in both systems (common random numbers)."""
    digest = hashlib.sha256(f"{pair_seed}|{step}|{role}|{attempt}".encode()).hexdigest()
    return int(digest, 16) % (2**31 - 1)
