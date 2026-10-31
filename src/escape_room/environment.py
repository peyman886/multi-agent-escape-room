"""Deterministic mansion environment with partial observability.

``MansionEnv`` holds the full internal state (where every object is, what is locked) but exposes it only
through :meth:`observe`, which returns what an agent standing in the current room is allowed to know.
The same state and action always produce the same result: there is no randomness anywhere in this file.

The rule checks in :meth:`check` read only observable facts, so a violation message can never reveal what
an unvisited room contains. :class:`~escape_room.validator.Validator` and :meth:`step` share them.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from escape_room.contracts import (
    InspectAction,
    MoveAction,
    Observation,
    UseAction,
    VisibleObject,
)
from escape_room.world import (
    EXIT_ROOM,
    GOAL,
    ITEM_PLACEMENT,
    START_ROOM,
    WORLD,
    Direction,
    Item,
    ItemType,
    WorldMap,
)

type GameAction = MoveAction | InspectAction | UseAction

CLUE_REWARD = 10
EXIT_REWARD = 100


class RuleCode(StrEnum):
    NO_PASSAGE = "E_NO_PASSAGE"
    LOCKED = "E_LOCKED"
    NOT_VISIBLE = "E_NOT_VISIBLE"
    ALREADY_HELD = "E_ALREADY_HELD"
    NOT_USABLE = "E_NOT_USABLE"
    NOT_IN_INVENTORY = "E_NOT_IN_INVENTORY"
    BAD_TARGET = "E_BAD_TARGET"
    NOT_LOCKED = "E_NOT_LOCKED"
    WRONG_KEY = "E_WRONG_KEY"
    GAME_OVER = "E_GAME_OVER"


@dataclass(frozen=True)
class Violation:
    code: RuleCode
    message: str


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    message: str
    reward: int
    new_clues: tuple[str, ...]
    reached_exit: bool
    unlocked: str | None = None  # id of the passage this action unlocked (public map knowledge)


class IllegalActionError(RuntimeError):
    def __init__(self, violation: Violation) -> None:
        super().__init__(f"{violation.code}: {violation.message}")
        self.violation = violation


class MansionEnv:
    def __init__(
        self, world: WorldMap = WORLD, placement: dict[str, tuple[Item, ...]] = ITEM_PLACEMENT
    ) -> None:
        self.world = world
        self._placement = placement
        self.reset()

    # ------------------------------------------------------------------ state

    def reset(self) -> Observation:
        self._room = START_ROOM
        self._inventory: list[str] = []
        self._locked = {p.id for p in self.world.passages if p.key}
        self._inspected: set[str] = set()
        self._collected: set[str] = set()
        self._clues_found: set[str] = set()
        return self.observe()

    @property
    def done(self) -> bool:
        return self._room == EXIT_ROOM

    def observe(self) -> Observation:
        exits: dict[str, str] = {}
        locked: dict[str, str] = {}
        for direction, passage in self.world.links(self._room).items():
            exits[direction] = passage.other_side(self._room)
            if passage.id in self._locked and passage.key:
                locked[direction] = passage.key
        return Observation(
            location=self._room,
            inventory=list(self._inventory),
            objects=[self._visible(item) for item in self._visible_items()],
            goal=GOAL,
            exits=exits,
            locked_exits=locked,
        )

    def internal_state(self) -> dict[str, object]:
        """Full state for the experiment logs only. Never put this into a prompt."""
        return {
            "room": self._room,
            "inventory": list(self._inventory),
            "locked": sorted(self._locked),
            "inspected": sorted(self._inspected),
            "collected": sorted(self._collected),
            "clues_found": sorted(self._clues_found),
        }

    # ------------------------------------------------------------------ rules

    def check(self, action: GameAction) -> Violation | None:
        """Legality of ``action`` in the current state, judged from observable facts only."""
        if self.done:
            return Violation(RuleCode.GAME_OVER, "The episode is over: you already reached the exit.")
        match action:
            case InspectAction():
                return None
            case MoveAction():
                return self._check_move(action.parameters.direction)
            case UseAction():
                return self._check_use(action)

    def step(self, action: GameAction) -> StepResult:
        if (violation := self.check(action)) is not None:
            raise IllegalActionError(violation)
        match action:
            case MoveAction():
                return self._move(action.parameters.direction)
            case InspectAction():
                return self._inspect()
            case UseAction():
                return self._use(action)

    # ------------------------------------------------------------------ checks

    def _check_move(self, direction: Direction) -> Violation | None:
        passage = self.world.passage(self._room, direction)
        if passage is None:
            return Violation(RuleCode.NO_PASSAGE, f"There is no passage {direction} of the {self._room}.")
        if passage.id in self._locked:
            return Violation(RuleCode.LOCKED, f"The {direction} door is locked; it needs the {passage.key}.")
        return None

    def _check_use(self, action: UseAction) -> Violation | None:
        object_id, target = action.parameters.object_id, action.parameters.target_id
        visible = {item.id: item for item in self._visible_items()}
        if object_id in visible and visible[object_id].type is ItemType.CLUE:
            return Violation(
                RuleCode.NOT_USABLE, f"{object_id} is a clue: inspect discovers clues, use does not."
            )
        if action.picks_up:
            if object_id in self._inventory:
                return Violation(RuleCode.ALREADY_HELD, f"You already carry the {object_id}.")
            if object_id not in visible:
                return Violation(RuleCode.NOT_VISIBLE, f"There is no visible object called {object_id} here.")
            return None
        direction = self._resolve_door(target)
        if direction is None:
            return Violation(
                RuleCode.BAD_TARGET,
                f"target_id {target!r} is neither 'inventory', a direction, nor a room next to the {self._room}.",
            )
        if object_id not in self._inventory:
            return Violation(RuleCode.NOT_IN_INVENTORY, f"You do not carry {object_id}; pick it up first.")
        passage = self.world.passage(self._room, direction)
        if passage is None:
            return Violation(RuleCode.NO_PASSAGE, f"There is no door {direction} of the {self._room}.")
        if passage.id not in self._locked:
            return Violation(RuleCode.NOT_LOCKED, f"The {direction} door is not locked.")
        if passage.key != object_id:
            return Violation(RuleCode.WRONG_KEY, f"The {object_id} does not fit the {direction} door.")
        return None

    def _resolve_door(self, target: str) -> Direction | None:
        if target in Direction:
            return Direction(target)
        return self.world.direction_to(self._room, target)

    # ------------------------------------------------------------------ effects

    def _move(self, direction: Direction) -> StepResult:
        passage = self.world.passage(self._room, direction)
        assert passage is not None  # guaranteed by check()
        self._room = passage.other_side(self._room)
        reached = self._room == EXIT_ROOM
        message = f"You walk {direction} into the {self._room}."
        if reached:
            message += " You escaped the mansion!"
        return StepResult(self.observe(), message, EXIT_REWARD if reached else 0, (), reached)

    def _inspect(self) -> StepResult:
        self._inspected.add(self._room)
        items = self._visible_items()
        new_clues = tuple(i.id for i in items if i.type is ItemType.CLUE and i.id not in self._clues_found)
        self._clues_found.update(new_clues)
        room = self.world.rooms[self._room]
        seen = "; ".join(f"{i.id} ({i.type}): {i.text}" for i in items) or "nothing of interest"
        message = f"{room.description} You see: {seen}."
        return StepResult(self.observe(), message, CLUE_REWARD * len(new_clues), new_clues, False)

    def _use(self, action: UseAction) -> StepResult:
        object_id = action.parameters.object_id
        if action.picks_up:
            self._collected.add(object_id)
            self._inventory.append(object_id)
            return StepResult(self.observe(), f"You pick up the {object_id}.", 0, (), False)
        direction = self._resolve_door(action.parameters.target_id)
        assert direction is not None  # guaranteed by check()
        passage = self.world.passage(self._room, direction)
        assert passage is not None
        self._locked.discard(passage.id)
        message = f"You unlock the {direction} door with the {object_id}; it leads to the {passage.other_side(self._room)}."
        return StepResult(self.observe(), message, 0, (), False, unlocked=passage.id)

    # ------------------------------------------------------------------ visibility

    def _visible_items(self) -> list[Item]:
        """Objects of the current room revealed by an earlier inspect and still lying there."""
        if self._room not in self._inspected:
            return []
        return [i for i in self._placement.get(self._room, ()) if i.id not in self._collected]

    def _visible(self, item: Item) -> VisibleObject:
        if item.type is ItemType.KEY:
            return VisibleObject(id=item.id, type="key", collected=False)
        return VisibleObject(id=item.id, type="clue", discovered=item.id in self._clues_found)
