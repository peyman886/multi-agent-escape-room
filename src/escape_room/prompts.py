"""Prompt texts of the two agents.

The division of labour is the point of the system: the Producer knows the rules of the game and proposes an action;
the Critic judges that action against explicit criteria (legality, progress, information, waste). Prompts contain
only public rules, the current observation, the visible memory and the executed actions. Nothing here can read the
environment's internal state, and no prompt contains a solution or a per-room instruction.
"""

from __future__ import annotations

from dataclasses import dataclass

from escape_room.contracts import CriticReview, Observation
from escape_room.memory import VisibleMemory
from escape_room.validator import ValidationReport
from escape_room.world import WorldMap

_ACTION_FORMS = """{"action": "move", "parameters": {"direction": "north|south|east|west"}}
{"action": "inspect", "parameters": {}}   <- reveals the objects of the current room and discovers its clue
{"action": "use", "parameters": {"object_id": "<key id>", "target_id": "inventory"}}   <- picks up a visible key
{"action": "use", "parameters": {"object_id": "<key id>", "target_id": "<direction>"}}   <- unlocks that door with a key you carry"""


@dataclass(frozen=True)
class PastAction:
    step: int
    action: str
    outcome: str
    location: str  # room after the action


@dataclass(frozen=True)
class AgentContext:
    """Everything an agent may see when it acts."""

    observation: Observation
    memory: VisibleMemory
    history: tuple[PastAction, ...]  # every executed action, oldest first
    step: int


@dataclass(frozen=True)
class Feedback:
    """Why the previous proposal was rejected (input of the single revision)."""

    proposal: str
    validation: ValidationReport
    critique: CriticReview | None


class PromptBook:
    def __init__(self, world: WorldMap, max_actions: int, history_window: int) -> None:
        self.max_actions = max_actions
        self.history_window = history_window
        rules = (
            f"Map (two-way passages; a locked door opens only with its key):\n{world.describe()}\n"
            "Rules: keys and clues are hidden until you inspect the room they are in; inspecting also discovers "
            "the room's clue. A key must be picked up before it can unlock a door, and it stays in the inventory.\n"
            f"Score: +100 for reaching the exit, +10 for each clue discovered for the first time, -5 for each illegal "
            f"proposal. At most {max_actions} actions."
        )
        self.producer_system = (
            'You are the PRODUCER agent in a text adventure. Your goal is to reach the room "exit".\n'
            f"{rules}\n"
            "Reply with exactly ONE JSON object and nothing else, in one of these forms "
            '(always both keys "action" and "parameters"; inspect takes {}):\n'
            f"{_ACTION_FORMS}"
        )
        self.critic_system = (
            "You are the CRITIC agent in a text adventure. The Producer proposed ONE action; judge whether it is a "
            'good next step towards the room "exit" and what it will lead to.\n'
            f"{rules}\n"
            f"Action forms and what they do:\n{_ACTION_FORMS}\n"
            "Judge the proposal on:\n"
            "- legality: the VALIDATOR report is the authority. If it says invalid, reject; if it says valid, never "
            "call the action illegal.\n"
            "- progress: does it bring the agent closer to the exit, or to a key needed for a locked door on the way?\n"
            "- information and score: a room that was never inspected may hide a key and a clue worth +10; leaving "
            "it, or stepping into the exit from it, without inspecting gives up points or costs actions later.\n"
            "- waste: inspecting a room again, undoing the previous move, or walking towards a door that stays locked.\n"
            "Approve a reasonable action; reject only for a clear problem.\n"
            "Reply with ONE JSON object: "
            '{"reason": "<one sentence>", "issue": "<main problem, empty if approved>", '
            '"suggestion": "<one concrete action such as move north, inspect, use brass_key inventory or '
            'use silver_key east; empty if approved>", "approved": true or false}'
        )

    def producer_user(self, ctx: AgentContext, feedback: Feedback | None) -> str:
        recent = ctx.history[-self.history_window :] if self.history_window else ()
        lines = "\n".join(f"{a.step}. {a.action} -> {_cut(a.outcome)}" for a in recent) or "none yet"
        parts = [
            self._state(ctx),
            f"Recent actions:\n{lines}",
            f"Actions used: {ctx.step} of {self.max_actions}.",
        ]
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
        trail = ", ".join(f"{a.action} ({a.location})" for a in ctx.history) or "none yet"
        return (
            f"{self._state(ctx)}\n"
            f"All actions so far (room after each): {trail}\n"
            f"Actions used: {ctx.step} of {self.max_actions}.\n"
            f"Proposed action: {_clip(proposal, 200)}\n"
            f"VALIDATOR: {validation.summary()}"
        )

    def _state(self, ctx: AgentContext) -> str:
        inspected_here = "yes" if ctx.observation.location in ctx.memory.inspected else "no"
        return (
            f"Observation: {ctx.observation.to_prompt_json()}\n"
            f"Memory: {ctx.memory.to_prompt()}\n"
            f"Current room already inspected: {inspected_here}"
        )


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _cut(text: str, limit: int = 160) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."
