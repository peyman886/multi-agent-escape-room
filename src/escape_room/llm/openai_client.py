"""Remote inference through any OpenAI-compatible Chat Completions endpoint (optional provider).

Chat APIs cannot continue a prefilled assistant turn, so JSON mode replaces the prefill. Token counts come
from the ``usage`` block of each response.
"""

from __future__ import annotations

import platform
import time
from typing import Any

from escape_room.config import GenerationConfig
from escape_room.llm.base import ChatRequest, Completion

_CHARS_PER_TOKEN_LOWER_BOUND = 3  # English JSON-ish text averages ~4 chars/token; 3 keeps the pre-check safe


class OpenAIChatClient:
    def __init__(
        self, model: str, base_url: str, api_key: str, generation: GenerationConfig, json_mode: bool = True
    ) -> None:
        from openai import OpenAI

        self.name = model
        self._base_url = base_url
        self._generation = generation
        self._json_mode = json_mode
        self._client = OpenAI(base_url=base_url, api_key=api_key, max_retries=5, timeout=60)

    def count_prompt_tokens(self, request: ChatRequest) -> int:
        return (len(request.system) + len(request.user)) // _CHARS_PER_TOKEN_LOWER_BOUND + 16

    def complete(self, request: ChatRequest) -> Completion:
        kwargs: dict[str, Any] = {
            "model": self.name,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "temperature": self._generation.temperature,
            "top_p": self._generation.top_p,
            "max_completion_tokens": request.max_new_tokens,
            "seed": request.seed,
        }
        if self._json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        started = time.perf_counter()
        response = self._client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - started
        text = response.choices[0].message.content or ""
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else self.count_prompt_tokens(request)
        completion_tokens = usage.completion_tokens if usage else request.max_new_tokens
        return Completion(text, prompt_tokens, completion_tokens, latency)

    def describe(self) -> dict[str, object]:
        import openai

        return {
            "provider": "OpenAI-compatible API",
            "base_url": self._base_url,
            "model": self.name,
            "json_mode": self._json_mode,
            "unsupported_settings": "top_k and repetition_penalty are not part of the Chat Completions API",
            "quantization": "unknown (hosted)",
            "openai": openai.__version__,
            "platform": platform.platform(),
        }
