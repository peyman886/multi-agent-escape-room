"""Local inference with Hugging Face transformers (Qwen2.5-1.5B-Instruct on the laptop GPU).

Token counts are exact: the prompt is the model's own chat template plus the prefill, tokenised once, and the
completion count is the number of generated ids (including the end-of-turn token the model emits).
"""

from __future__ import annotations

import platform
import time
from typing import Any

from escape_room.config import GenerationConfig
from escape_room.llm.base import ChatRequest, Completion


class TransformersChatClient:
    def __init__(
        self, model_id: str, generation: GenerationConfig, dtype: str = "auto", device: str = "auto"
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_id
        self._torch = torch
        self._generation = generation
        self._device = (
            "cuda"
            if device == "auto" and torch.cuda.is_available()
            else ("cpu" if device == "auto" else device)
        )
        self._dtype = _pick_dtype(torch, dtype, self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=self._dtype)
        self._model.to(self._device).eval()  # type: ignore[arg-type]  # transformers' decorator typing of .to()

    def _prompt(self, request: ChatRequest) -> str:
        # Always pass a system message: without one, Qwen's template injects its own default system prompt.
        messages = [{"role": "system", "content": request.system}, {"role": "user", "content": request.user}]
        template = str(
            self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
        return template + request.prefill

    def count_prompt_tokens(self, request: ChatRequest) -> int:
        return len(self._tokenizer(self._prompt(request), add_special_tokens=False)["input_ids"])

    def complete(self, request: ChatRequest) -> Completion:
        from transformers import set_seed

        encoded = self._tokenizer(self._prompt(request), return_tensors="pt", add_special_tokens=False).to(
            self._device
        )
        n_prompt = int(encoded["input_ids"].shape[1])
        set_seed(request.seed)
        started = time.perf_counter()
        with self._torch.inference_mode():
            output = self._model.generate(
                **encoded,
                max_new_tokens=request.max_new_tokens,
                pad_token_id=self._tokenizer.pad_token_id,
                **self._sampling_kwargs(),
            )
        generated = output[0, n_prompt:]
        text = request.prefill + str(self._tokenizer.decode(generated, skip_special_tokens=True))
        return Completion(text, n_prompt, int(generated.shape[0]), time.perf_counter() - started)

    def _sampling_kwargs(self) -> dict[str, Any]:
        g = self._generation
        # repetition_penalty is passed explicitly: the model card default (1.1) penalises the repeated quotes and
        # braces of JSON.
        if g.temperature == 0:
            return {
                "do_sample": False,
                "temperature": None,
                "top_p": None,
                "top_k": None,
                "repetition_penalty": g.repetition_penalty,
            }
        return {
            "do_sample": True,
            "temperature": g.temperature,
            "top_p": g.top_p,
            "top_k": g.top_k,
            "repetition_penalty": g.repetition_penalty,
        }

    def describe(self) -> dict[str, object]:
        import transformers

        torch = self._torch
        gpu = torch.cuda.get_device_name(0) if self._device == "cuda" else None
        return {
            "provider": "transformers (in-process)",
            "model": self.name,
            "device": self._device,
            "gpu": gpu,
            "cuda": torch.version.cuda,
            "dtype": str(self._dtype).removeprefix("torch."),
            "quantization": "none",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "platform": platform.platform(),
        }


def _pick_dtype(torch: Any, dtype: str, device: str) -> Any:
    if dtype != "auto":
        return getattr(torch, dtype)
    if device != "cuda":
        return torch.float32
    # bf16 needs compute capability >= 8.0 (Ampere); the RTX 2080 (Turing, 7.5) runs fp16.
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16
