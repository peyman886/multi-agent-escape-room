"""JSON message contracts shared by the agents, the Validator and the environment.

Every model forbids unknown keys and uses strict types, so ``{"direction": 1}`` or an extra ``"why"`` field is a
structural error rather than something silently coerced.
"""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, TypeAdapter

from escape_room.world import Direction

PICK_UP_TARGETS = frozenset({"inventory", ""})


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


# ---------------------------------------------------------------- Producer output (an action)


class MoveParameters(_Contract):
    direction: Direction


class NoParameters(_Contract):
    pass


class UseParameters(_Contract):
    object_id: StrictStr = Field(min_length=1)
    target_id: StrictStr = ""


class MoveAction(_Contract):
    action: Literal["move"]
    parameters: MoveParameters


class InspectAction(_Contract):
    action: Literal["inspect"]
    parameters: NoParameters


class UseAction(_Contract):
    action: Literal["use"]
    parameters: UseParameters

    @property
    def picks_up(self) -> bool:
        return self.parameters.target_id in PICK_UP_TARGETS


Action = Annotated[MoveAction | InspectAction | UseAction, Field(discriminator="action")]
ACTION_ADAPTER: TypeAdapter[MoveAction | InspectAction | UseAction] = TypeAdapter(Action)


def parse_action(payload: object) -> MoveAction | InspectAction | UseAction:
    """Validates a decoded JSON object against the action contract (raises ``pydantic.ValidationError``).

    JSON-compatible validation: enum values arrive as strings, so this runs in JSON mode.
    """
    return ACTION_ADAPTER.validate_json(json.dumps(payload))


def action_to_dict(action: MoveAction | InspectAction | UseAction) -> dict[str, object]:
    return action.model_dump(mode="json")


def describe_action(action: MoveAction | InspectAction | UseAction) -> str:
    """Short human/LLM readable form: ``move north``, ``inspect``, ``use brass_key -> inventory``."""
    match action:
        case MoveAction():
            return f"move {action.parameters.direction}"
        case InspectAction():
            return "inspect"
        case UseAction():
            target = action.parameters.target_id or "inventory"
            return f"use {action.parameters.object_id} -> {target}"


# ---------------------------------------------------------------- Critic output


class CriticReview(_Contract):
    issue: StrictStr
    reason: StrictStr
    suggestion: StrictStr
    approved: StrictBool

    def normalised(self) -> CriticReview:
        """The brief: an approval carries empty ``issue`` and ``suggestion``."""
        if self.approved and (self.issue or self.suggestion):
            return self.model_copy(update={"issue": "", "suggestion": ""})
        return self


# ---------------------------------------------------------------- Observation (what the agents see)


class VisibleObject(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    type: Literal["key", "clue"]
    visible: bool = True
    collected: bool | None = None
    discovered: bool | None = None


class Observation(BaseModel):
    """The only view of the environment that reaches the agents (four required fields + current exits)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    location: str
    inventory: list[str]
    objects: list[VisibleObject]
    goal: str
    exits: dict[str, str]
    locked_exits: dict[str, str]

    def to_prompt_json(self) -> str:
        return self.model_dump_json(exclude_none=True)
