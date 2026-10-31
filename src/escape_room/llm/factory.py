"""Builds the configured :class:`LLMClient` (the only place that knows the concrete classes)."""

from __future__ import annotations

import os

from escape_room.config import GenerationConfig, OpenAIProvider, ProviderConfig, TransformersProvider
from escape_room.llm.base import LLMClient


class MissingCredentialsError(RuntimeError):
    pass


def create_client(provider: ProviderConfig, generation: GenerationConfig) -> LLMClient:
    match provider:
        case TransformersProvider():
            from escape_room.llm.transformers_client import TransformersChatClient

            return TransformersChatClient(provider.model, generation, provider.dtype, provider.device)
        case OpenAIProvider():
            from escape_room.llm.openai_client import OpenAIChatClient

            api_key = os.environ.get(provider.api_key_env)
            if not api_key:
                raise MissingCredentialsError(f"set {provider.api_key_env} in .env to use {provider.model}")
            return OpenAIChatClient(
                provider.model, provider.base_url, api_key, generation, provider.json_mode
            )
