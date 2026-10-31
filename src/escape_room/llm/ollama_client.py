"""Local inference through an Ollama server on the laptop GPU (Qwen3-4B-Instruct-2507, GGUF Q8_0).

The prompt is rendered with the model's Hugging Face chat template and sent in ``raw`` mode, so Ollama applies no
template of its own: the assistant prefill works, and the input-token count is exact (it is computed from the same
string). The output-token count is Ollama's ``eval_count``.
"""

from __future__ import annotations

import platform
import time
from typing import Any

import httpx

from escape_room.config import GenerationConfig
from escape_room.llm.base import ChatRequest, Completion
from escape_room.llm.chat_template import ChatTemplate

_STOP = ["<|im_end|>", "<|endoftext|>"]


class OllamaChatClient:
    def __init__(
        self, model: str, tokenizer: str, base_url: str, generation: GenerationConfig, num_ctx: int = 4096
    ) -> None:
        self.name = model
        self._tokenizer_id = tokenizer
        self._template = ChatTemplate(tokenizer)
        self._generation = generation
        self._num_ctx = num_ctx
        self._http = httpx.Client(base_url=base_url, timeout=180)
        self._base_url = base_url

    def count_prompt_tokens(self, request: ChatRequest) -> int:
        return self._template.count(self._template.render(request))

    def complete(self, request: ChatRequest) -> Completion:
        prompt = self._template.render(request)
        started = time.perf_counter()
        response = self._http.post(
            "/api/generate",
            json={
                "model": self.name,
                "prompt": prompt,
                "raw": True,
                "stream": False,
                "keep_alive": "30m",
                "options": self._options(request),
            },
        )
        response.raise_for_status()
        body: dict[str, Any] = response.json()
        latency = time.perf_counter() - started
        text = request.prefill + str(body.get("response", ""))
        return Completion(text, self._template.count(prompt), int(body.get("eval_count", 0)), latency)

    def _options(self, request: ChatRequest) -> dict[str, Any]:
        g = self._generation
        return {
            "temperature": g.temperature,
            "top_p": g.top_p,
            "top_k": g.top_k,
            "min_p": g.min_p,
            "repeat_penalty": g.repetition_penalty,
            "seed": request.seed,
            "num_predict": request.max_new_tokens,
            "num_ctx": self._num_ctx,
            "stop": _STOP,
        }

    def describe(self) -> dict[str, object]:
        try:
            version = self._http.get("/api/version").json().get("version")
            details = self._http.post("/api/show", json={"model": self.name}).json().get("details", {})
        except httpx.HTTPError:
            version, details = None, {}
        return {
            "provider": "Ollama (local GPU, raw prompt with the model's own chat template)",
            "model": self.name,
            "tokenizer": self._tokenizer_id,
            "base_url": self._base_url,
            "ollama": version,
            "parameters": details.get("parameter_size"),
            "quantization": details.get("quantization_level"),
            "num_ctx": self._num_ctx,
            "gpu": _gpu_name(),
            "platform": platform.platform(),
        }


def _gpu_name() -> str | None:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        return None
