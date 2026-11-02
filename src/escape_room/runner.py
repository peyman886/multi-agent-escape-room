"""Runs one episode: wires a fresh environment, budget, agents and graph together and invokes the graph."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

from escape_room.config import AppConfig
from escape_room.critic import Critic
from escape_room.environment import MansionEnv
from escape_room.fallback_policy import FallbackPolicy
from escape_room.graph import CycleNodes, EpisodeServices, Turn, build_graph, initial_state
from escape_room.llm import BudgetedLLM, LLMClient, TokenBudget
from escape_room.metrics import summarize_episode
from escape_room.producer import Producer
from escape_room.prompts import PromptBook
from escape_room.recorder import EpisodeRecorder, Event, Listener
from escape_room.validator import Validator

type System = Literal["two_agent", "baseline"]


@dataclass(frozen=True)
class EpisodeSpec:
    run_id: str
    system: System
    pair_seed: int
    pair: int = 0
    provider: str = ""


@dataclass(frozen=True)
class EpisodeRecord:
    summary: dict[str, Any]
    history: list[Turn]
    events: list[Event]


def run_episode(
    spec: EpisodeSpec,
    client: LLMClient,
    config: AppConfig,
    listener: Listener | None = None,
    prompts: PromptBook | None = None,
) -> EpisodeRecord:
    """``prompts`` replaces the standard prompt texts (used only by the ablation in experiments/)."""
    game, generation = config.game, config.generation
    env = MansionEnv()
    validator = Validator(env)
    budget = TokenBudget(game.token_budget)
    llm = BudgetedLLM(client, budget)
    prompts = prompts or PromptBook(env.world, game.max_actions, game.history_window)
    use_critic = spec.system == "two_agent"
    recorder = EpisodeRecorder(spec.run_id, budget, listener)
    nodes = CycleNodes(
        EpisodeServices(
            env=env,
            validator=validator,
            producer=Producer(llm, prompts, generation.max_new_tokens.producer),
            critic=Critic(llm, prompts, generation.max_new_tokens.critic) if use_critic else None,
            fallback=FallbackPolicy(env.world, validator, game.fallback_attempts),
            recorder=recorder,
            game=game,
            pair_seed=spec.pair_seed,
        )
    )
    app = build_graph(nodes, use_critic=use_critic, max_revisions=game.max_revisions)

    meta = {
        "run_id": spec.run_id,
        "pair": spec.pair,
        "system": spec.system,
        "seed": spec.pair_seed,
        "provider": spec.provider,
        "model": client.name,
    }
    recorder.emit(
        "episode_start",
        0,
        **meta,
        token_budget=game.token_budget,
        observation=env.observe().model_dump(exclude_none=True),
    )
    started = time.perf_counter()
    final = app.invoke(initial_state(env.observe()), {"recursion_limit": game.recursion_limit})
    runtime = time.perf_counter() - started

    summary = summarize_episode(
        meta,
        final,
        recorder.events,
        tokens={"prompt": budget.prompt_tokens, "completion": budget.completion_tokens},
        calls=dict(llm.calls),
        runtime_s=runtime,
    )
    recorder.emit("episode_end", final["step"], summary=summary, env_internal=env.internal_state())
    return EpisodeRecord(summary, final["history"], recorder.events)
