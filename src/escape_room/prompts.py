"""Prompt texts of the two agents.

Prompts are short on purpose (the whole episode shares a 30k-token budget) and contain only public rules, the
current observation, the visible memory and the last few executed actions. Nothing here can read the
environment's internal state.
"""

from __future__ import annotations

from dataclasses import dataclass

from escape_room.contracts import CriticReview, Observation
from escape_room.memory import VisibleMemory
from escape_room.validator import ValidationReport
from escape_room.world import WorldMap

_ACTION_FORMS = """{"action": "move", "parameters": {"direction": "north|south|east|west"}}
{"action": "inspect", "parameters": {}}   <- reveals the objects of the current room and discovers its clues
{"action": "use", "parameters": {"object_id": "<key id>", "target_id": "inventory"}}   <- picks up a visible key
{"action": "use", "parameters": {"object_id": "<key id>", "target_id": "<direction>"}}   <- unlocks that door with a key you carry"""


@dataclass(frozen=True)
class RecentAction:
    step: int
    action: str
    outcome: str


@dataclass(frozen=True)
class AgentContext:
    """Everything an agent may see when it acts."""

    observation: Observation
    memory: VisibleMemory
    recent: tuple[RecentAction, ...]
    step: int


@dataclass(frozen=True)
class Feedback:
    """Why the previous proposal was rejected (input of the single revision)."""

    proposal: str
    validation: ValidationReport
    critique: CriticReview | None


class PromptBook:
    def __init__(self, world: WorldMap, max_actions: int) -> None:
        self.max_actions = max_actions
        rules = (
            f"Map (two-way passages; a locked door opens only with its key):\n{world.describe()}\n"
            "Objects are unknown until you inspect the room. A key stays in the inventory after unlocking.\n"
            f"Score: +100 reaching the exit, +10 per new clue, -5 per illegal proposal. At most {max_actions} actions."
        )
        self.producer_system = (
            'You are the PRODUCER agent of a text adventure. Goal: reach the room "exit".\n'
            f"{rules}\n"
            "Answer with exactly ONE JSON object and nothing else, in one of these forms:\n"
            f"{_ACTION_FORMS}\n"
            "Never inspect the same room twice. Do not walk back and forth."
        )
        # Compact on purpose: the Critic runs once per proposal on the same budget, so it gets the map and its
        # review rules but neither the action catalogue nor the outcome texts of past actions (DECISIONS D16).
        self.critic_system = (
            "You are the CRITIC of a text adventure. You judge ONE action proposed by the Producer. "
            'Goal: reach the room "exit" with few actions.\n'
            f"Map (two-way; a locked door needs its key):\n{world.describe()}\n"
            "Reject when: the VALIDATOR says invalid; it inspects an already inspected room; it goes straight back "
            "to the previous room; it walks to a locked door without its key. Otherwise approve.\n"
            'Answer with ONE JSON object: {"reason": "<short>", "issue": "<problem, or empty>", '
            '"suggestion": "<better action such as move north | inspect | use brass_key inventory | '
            'use silver_key east, or empty>", "approved": true or false}'
        )

    def producer_user(self, ctx: AgentContext, feedback: Feedback | None) -> str:
        parts = [self._situation(ctx)]
        if feedback is not None:
            parts.append(
                "Your previous proposal was rejected.\n"
                f"Proposal: {_clip(feedback.proposal, 200)}\n"
                f"Validator: {feedback.validation.summary()}"
            )
            if feedback.critique is not None:
                c = feedback.critique
                parts.append(f"Critic: issue={c.issue!r}; reason={c.reason!r}; suggestion={c.suggestion!r}")
            parts.append("Give a corrected action as ONE JSON object.")
        else:
            parts.append("Give your next action as ONE JSON object.")
        return "\n".join(parts)

    def critic_user(self, ctx: AgentContext, proposal: str, validation: ValidationReport) -> str:
        return (
            f"{self._situation(ctx, outcomes=False)}\n"
            f"Proposed action: {_clip(proposal, 200)}\n"
            f"VALIDATOR: {validation.summary()}"
        )

    def _situation(self, ctx: AgentContext, outcomes: bool = True) -> str:
        """Producer: recent actions with their outcomes. Critic: the action names only."""
        if outcomes:
            recent = "\n" + (
                "\n".join(f"{r.step}. {r.action} -> {_cut(r.outcome)}" for r in ctx.recent) or "none yet"
            )
        else:
            recent = " " + (", ".join(r.action for r in ctx.recent) or "none yet")
        inspected_here = "yes" if ctx.observation.location in ctx.memory.inspected else "no"
        return (
            f"Observation: {ctx.observation.to_prompt_json()}\n"
            f"Memory: {ctx.memory.to_prompt()}\n"
            f"Current room already inspected: {inspected_here}\n"
            f"Recent actions:{recent}\n"
            f"Actions used: {ctx.step} of {self.max_actions}."
        )


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _cut(text: str, limit: int = 160) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."
