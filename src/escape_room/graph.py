"""The interaction cycle as a LangGraph ``StateGraph``.

Two-agent system::

    START → producer → validator → critic ─┬─ valid & approved ──────────────→ execute ─┬→ producer (next action)
                ↑                          ├─ rejected, revision left → producer       └→ END (exit / limits)
                └──────────────────────────┘─ rejected, no revision  → fallback → execute

Baseline: the same graph without the ``critic`` node; the decision is taken right after the validator
(``approved`` is implicitly true). Every node, prompt, budget and log is shared, so the only difference between
the two systems is the Critic (DECISIONS D7).
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from escape_room.config import GameConfig
from escape_room.contracts import CriticReview, InspectAction, Observation, describe_action, parse_action
from escape_room.critic import Critic
from escape_room.environment import MansionEnv
from escape_room.fallback_policy import FallbackPolicy
from escape_room.llm import BudgetExhaustedError, call_seed
from escape_room.memory import VisibleMemory
from escape_room.producer import Producer
from escape_room.prompts import AgentContext, Feedback
from escape_room.recorder import EpisodeRecorder
from escape_room.validator import ValidationReport, Validator

type Status = Literal["running", "exit_reached", "max_actions", "token_budget", "fallback_failed"]
type Source = Literal["producer", "revision", "fallback"]


class Turn(TypedDict):
    """One executed action with everything the system saw while choosing it (visible information only)."""

    step: int
    action: dict[str, Any]
    action_text: str
    source: Source
    message: str
    reward: int
    observation: dict[str, Any]
    cycle: list[dict[str, Any]]


class EpisodeState(TypedDict):
    observation: Observation
    memory: VisibleMemory
    history: Annotated[list[Turn], operator.add]
    step: int  # actions executed so far
    attempt: int  # 0 = initial proposal of this turn, 1 = the revision
    proposal: str | None
    validation: ValidationReport | None
    critique: CriticReview | None
    cycle: list[dict[str, Any]]  # transcript of the current turn
    fallback_action: dict[str, Any] | None
    clues: int
    invalid: int  # I of the reward formula: rejected Producer proposals
    reached_exit: bool
    status: Status


def initial_state(observation: Observation) -> EpisodeState:
    return EpisodeState(
        observation=observation,
        memory=VisibleMemory().observe(observation),
        history=[],
        step=0,
        attempt=0,
        proposal=None,
        validation=None,
        critique=None,
        cycle=[],
        fallback_action=None,
        clues=0,
        invalid=0,
        reached_exit=False,
        status="running",
    )


@dataclass
class EpisodeServices:
    env: MansionEnv
    validator: Validator
    producer: Producer
    critic: Critic | None
    fallback: FallbackPolicy
    recorder: EpisodeRecorder
    game: GameConfig
    pair_seed: int


class CycleNodes:
    """The graph's nodes. Each returns a partial state update; none of them reads the env's internal state
    except ``execute``, which acts on the env and records its full state in the log only."""

    def __init__(self, services: EpisodeServices) -> None:
        self.s = services

    # ------------------------------------------------------------------ agents

    def producer(self, state: EpisodeState) -> dict[str, Any]:
        revising = state["validation"] is not None
        attempt = state["attempt"] + 1 if revising else 0
        feedback = (
            Feedback(state["proposal"] or "", state["validation"], state["critique"])
            if revising and state["validation"] is not None
            else None
        )
        seed = call_seed(self.s.pair_seed, state["step"], "producer", attempt)
        try:
            completion = self.s.producer.propose(self._context(state), feedback, seed)
        except BudgetExhaustedError as exc:
            self.s.recorder.emit("budget_exhausted", state["step"], role="producer", detail=str(exc))
            return {"status": "token_budget"}
        entry = {
            "kind": "proposal",
            "attempt": attempt,
            "text": completion.text,
            "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens,
            "latency_s": round(completion.latency_s, 3),
            "seed": seed,
        }
        self.s.recorder.emit("proposal", state["step"], **{k: v for k, v in entry.items() if k != "kind"})
        return {
            "attempt": attempt,
            "proposal": completion.text,
            "validation": None,
            "critique": None,
            "cycle": [*state["cycle"], entry],
        }

    def validator(self, state: EpisodeState) -> dict[str, Any]:
        report = self.s.validator.validate_text(state["proposal"] or "")
        self.s.recorder.emit("validation", state["step"], attempt=state["attempt"], **report.to_dict())
        return {
            "validation": report,
            "invalid": state["invalid"] + (0 if report.valid else 1),
            "cycle": [
                *state["cycle"],
                {"kind": "validation", "attempt": state["attempt"], **report.to_dict()},
            ],
        }

    def critic(self, state: EpisodeState) -> dict[str, Any]:
        assert self.s.critic is not None and state["validation"] is not None
        seed = call_seed(self.s.pair_seed, state["step"], "critic", state["attempt"])
        try:
            verdict = self.s.critic.review(
                self._context(state), state["proposal"] or "", state["validation"], seed
            )
        except BudgetExhaustedError as exc:
            self.s.recorder.emit("budget_exhausted", state["step"], role="critic", detail=str(exc))
            return {"status": "token_budget"}
        entry = {
            "kind": "critique",
            "attempt": state["attempt"],
            "text": verdict.completion.text,
            **verdict.review.model_dump(),
            "parse_error": verdict.parse_error,
            "approved_invalid": verdict.review.approved and not state["validation"].valid,
            "prompt_tokens": verdict.completion.prompt_tokens,
            "completion_tokens": verdict.completion.completion_tokens,
            "latency_s": round(verdict.completion.latency_s, 3),
            "seed": seed,
        }
        self.s.recorder.emit("critique", state["step"], **{k: v for k, v in entry.items() if k != "kind"})
        return {"critique": verdict.review, "cycle": [*state["cycle"], entry]}

    # ------------------------------------------------------------------ fallback and execution

    def fallback(self, state: EpisodeState) -> dict[str, Any]:
        suggestion = state["critique"].suggestion if state["critique"] is not None else None
        outcome = self.s.fallback.choose(state["observation"], state["memory"], suggestion)
        entries = []
        for i, attempt in enumerate(outcome.attempts, start=1):
            entry = {
                "kind": "fallback",
                "try": i,
                "strategy": attempt.strategy,
                "candidate": attempt.action,
                **attempt.report.to_dict(),
            }
            self.s.recorder.emit(
                "fallback_attempt", state["step"], **{k: v for k, v in entry.items() if k != "kind"}
            )
            entries.append(entry)
        update: dict[str, Any] = {"cycle": [*state["cycle"], *entries], "fallback_action": outcome.action}
        if outcome.action is None:
            self.s.recorder.emit("fallback_failed", state["step"], tries=len(outcome.attempts))
            update["status"] = "fallback_failed"
        return update

    def execute(self, state: EpisodeState) -> dict[str, Any]:
        source: Source
        if state["fallback_action"] is not None:
            action_dict, source = state["fallback_action"], "fallback"
        else:
            assert state["validation"] is not None and state["validation"].action is not None
            action_dict, source = (
                state["validation"].action,
                ("producer" if state["attempt"] == 0 else "revision"),
            )
        action = parse_action(action_dict)
        result = self.s.env.step(action)
        step = state["step"] + 1
        status: Status = "running"
        if result.reached_exit:
            status = "exit_reached"
        elif step >= self.s.game.max_actions:
            status = "max_actions"
        observation = result.observation.model_dump(exclude_none=True)
        turn = Turn(
            step=step,
            action=action_dict,
            action_text=describe_action(action),
            source=source,
            message=result.message,
            reward=result.reward,
            observation=observation,
            cycle=state["cycle"],
        )
        self.s.recorder.emit(
            "execution",
            step,
            action=action_dict,
            source=source,
            message=result.message,
            reward=result.reward,
            new_clues=list(result.new_clues),
            observation=observation,
            env_internal=self.s.env.internal_state(),
        )
        return {
            "observation": result.observation,
            "memory": state["memory"].observe(
                result.observation, inspected=isinstance(action, InspectAction), unlocked=result.unlocked
            ),
            "history": [turn],
            "step": step,
            "clues": state["clues"] + len(result.new_clues),
            "reached_exit": result.reached_exit,
            "status": status,
            # a new turn starts from a clean cycle
            "attempt": 0,
            "proposal": None,
            "validation": None,
            "critique": None,
            "cycle": [],
            "fallback_action": None,
        }

    # ------------------------------------------------------------------ helpers

    def _context(self, state: EpisodeState) -> AgentContext:
        window = self.s.game.history_window
        recent = state["history"][-window:] if window else []
        return AgentContext(
            observation=state["observation"],
            memory=state["memory"],
            recent_actions=tuple(f"{t['step']}. {t['action_text']} -> {_clip(t['message'])}" for t in recent),
            step=state["step"],
        )


def _clip(text: str, limit: int = 160) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ---------------------------------------------------------------------- routing


def route_decision(state: EpisodeState, *, use_critic: bool, max_revisions: int) -> str:
    """Executes only a valid AND approved action; otherwise one revision, then the fallback."""
    if state["status"] != "running":
        return END
    validation = state["validation"]
    approved = state["critique"].approved if use_critic and state["critique"] is not None else not use_critic
    if validation is not None and validation.valid and approved:
        return "execute"
    if state["attempt"] < max_revisions:
        return "producer"
    return "fallback"


def _running_then(next_node: str, state: EpisodeState) -> str:
    return next_node if state["status"] == "running" else END


def build_graph(nodes: CycleNodes, *, use_critic: bool, max_revisions: int = 1) -> CompiledStateGraph:
    graph = StateGraph(EpisodeState)
    graph.add_node("producer", nodes.producer)
    graph.add_node("validator", nodes.validator)
    graph.add_node("fallback", nodes.fallback)
    graph.add_node("execute", nodes.execute)

    decide = partial(route_decision, use_critic=use_critic, max_revisions=max_revisions)
    graph.add_edge(START, "producer")
    graph.add_conditional_edges("producer", partial(_running_then, "validator"), ["validator", END])
    if use_critic:
        graph.add_node("critic", nodes.critic)
        graph.add_edge("validator", "critic")
        graph.add_conditional_edges("critic", decide, ["execute", "producer", "fallback", END])
    else:
        graph.add_conditional_edges("validator", decide, ["execute", "producer", "fallback", END])
    graph.add_conditional_edges("fallback", partial(_running_then, "execute"), ["execute", END])
    graph.add_conditional_edges("execute", partial(_running_then, "producer"), ["producer", END])
    return graph.compile()
