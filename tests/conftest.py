from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pytest

from escape_room.config import AppConfig, load_config
from escape_room.llm import ChatRequest, Completion

type Script = Callable[[ChatRequest], str]


@dataclass
class ScriptedClient:
    """Test double for :class:`LLMClient`: replies come from a function of the request; prompts are kept."""

    script: Script
    name: str = "scripted"
    requests: list[ChatRequest] = field(default_factory=list)

    def count_prompt_tokens(self, request: ChatRequest) -> int:
        return (len(request.system) + len(request.user)) // 4

    def complete(self, request: ChatRequest) -> Completion:
        self.requests.append(request)
        text = self.script(request)
        return Completion(text, self.count_prompt_tokens(request), max(1, len(text) // 4), 0.0)

    def describe(self) -> dict[str, object]:
        return {"provider": "scripted"}


def is_critic(request: ChatRequest) -> bool:
    return request.system.startswith("You are the CRITIC")


@pytest.fixture
def config() -> AppConfig:
    return load_config()
