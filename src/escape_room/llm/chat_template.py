"""The model's own chat template, taken from its Hugging Face tokenizer.

Both local clients render prompts through it, so the text sent to the model and the token count charged to the
budget come from the same string: input tokens are counted exactly, template and prefill included.
"""

from __future__ import annotations

from typing import Any

from escape_room.llm.base import ChatRequest


class ChatTemplate:
    def __init__(self, tokenizer_id: str) -> None:
        from transformers import AutoTokenizer

        self.tokenizer: Any = AutoTokenizer.from_pretrained(tokenizer_id)

    def render(self, request: ChatRequest) -> str:
        # Always pass a system message: without one, Qwen's template injects its own default system prompt.
        # enable_thinking=False keeps hybrid Qwen3 checkpoints in non-thinking mode (ignored by other templates).
        messages = [{"role": "system", "content": request.system}, {"role": "user", "content": request.user}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return str(text) + request.prefill

    def count(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
