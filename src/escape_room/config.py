"""Typed view of ``config.json``: game limits, generation settings, LLM providers and the experiment protocol.

Everything that changes an experiment's outcome lives in that one file, so a run is reproducible from the
config snapshot stored next to its results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GameConfig(_Strict):
    max_actions: int = Field(30, gt=0)
    token_budget: int = Field(30_000, gt=0)
    max_revisions: int = Field(1, ge=0)
    fallback_attempts: int = Field(3, gt=0)
    history_window: int = Field(4, ge=0)
    recursion_limit: int = Field(400, gt=0)


class MaxNewTokens(_Strict):
    producer: int = Field(64, gt=0)
    critic: int = Field(128, gt=0)


class GenerationConfig(_Strict):
    temperature: float = Field(0.3, ge=0)
    top_p: float = Field(0.8, gt=0, le=1)
    top_k: int = Field(20, ge=0)
    min_p: float = Field(0.0, ge=0, le=1)
    repetition_penalty: float = Field(1.0, gt=0)
    max_new_tokens: MaxNewTokens = MaxNewTokens()


class TransformersProvider(_Strict):
    kind: Literal["transformers"]
    model: str
    dtype: Literal["auto", "float16", "bfloat16", "float32"] = "auto"
    device: Literal["auto", "cuda", "cpu"] = "auto"


class OllamaProvider(_Strict):
    kind: Literal["ollama"]
    model: str  # Ollama tag
    tokenizer: str  # Hugging Face id of the same model: its chat template renders and counts the prompt
    base_url: str = "http://localhost:11434"  # OLLAMA_BASE_URL overrides it (e.g. inside Docker)
    num_ctx: int = Field(4096, gt=0)


class OpenAIProvider(_Strict):
    kind: Literal["openai"]
    model: str
    base_url: str
    api_key_env: str
    json_mode: bool = True


ProviderConfig = Annotated[
    TransformersProvider | OllamaProvider | OpenAIProvider, Field(discriminator="kind")
]


class ExperimentConfig(_Strict):
    default_provider: str
    pair_seeds: list[int] = Field(min_length=1)
    results_dir: str = "experiments/results"


class TuningConfig(_Strict):
    """Grid search over sampling settings, on seeds kept apart from the reported pairs."""

    seeds: list[int] = Field(min_length=1)
    grid: dict[Literal["temperature", "top_p", "top_k", "min_p"], list[float]]


class AppConfig(_Strict):
    game: GameConfig
    generation: GenerationConfig
    providers: dict[str, ProviderConfig]
    experiment: ExperimentConfig
    tuning: TuningConfig | None = None

    def provider(self, name: str | None = None) -> tuple[str, ProviderConfig]:
        key = name or self.experiment.default_provider
        if key not in self.providers:
            raise KeyError(f"unknown provider {key!r}; choose one of {sorted(self.providers)}")
        return key, self.providers[key]

    def results_path(self) -> Path:
        return PROJECT_ROOT / self.experiment.results_dir


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    return AppConfig.model_validate(json.loads(path.read_text(encoding="utf-8")))
