"""The Ollama client sends the rendered prompt in raw mode and charges exact token counts (no server needed)."""

from __future__ import annotations

import json

import httpx
import pytest

from escape_room.config import GenerationConfig
from escape_room.llm import ChatRequest, ollama_client


class FakeTemplate:
    def __init__(self, tokenizer_id: str) -> None:
        self.tokenizer_id = tokenizer_id

    def render(self, request: ChatRequest) -> str:
        return f"<sys>{request.system}<user>{request.user}<assistant>{request.prefill}"

    def count(self, text: str) -> int:
        return len(text.split())


def test_raw_request_prefill_and_token_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200, json={"response": 'move", "parameters": {"direction": "north"}}', "eval_count": 9}
        )

    monkeypatch.setattr(ollama_client, "ChatTemplate", FakeTemplate)
    client = ollama_client.OllamaChatClient(
        "qwen3:test", "tok", "http://ollama", GenerationConfig(temperature=0.2)
    )
    client._http = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))

    request = ChatRequest("rules", "state", max_new_tokens=64, seed=7, prefill='{"action": "')
    completion = client.complete(request)

    body = sent[0]
    assert body["raw"] is True and body["stream"] is False
    assert body["prompt"].endswith('{"action": "')
    assert body["options"]["seed"] == 7 and body["options"]["num_predict"] == 64
    assert body["options"]["temperature"] == 0.2
    assert completion.text == '{"action": "move", "parameters": {"direction": "north"}}'
    assert completion.prompt_tokens == len(body["prompt"].split()) == client.count_prompt_tokens(request)
    assert completion.completion_tokens == 9
