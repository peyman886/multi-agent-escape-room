"""Fallback Policy: a rule-based safety net used when the revision chance is spent without an executable action.

It spends no tokens and is fully deterministic. Candidates are tried in order and every one goes through the
same :class:`Validator` as the agents' proposals; at most ``max_attempts`` candidates are tried:

1. ``critic_suggestion`` — the Critic's last ``suggestion`` turned into an action (two-agent system only);
2. ``planner``           — next step of a plan over *visible* knowledge (see :func:`plan_next_action`);
3. ``safe``              — an always-legal move to a new room, or ``inspect``.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

from escape_room.contracts import Observation
from escape_room.memory import VisibleMemory
from escape_room.validator import ValidationReport, Validator, extract_json_object
from escape_room.world import EXIT_ROOM, Direction, WorldMap

type ActionDict = dict[str, object]


@dataclass(frozen=True)
class FallbackAttempt:
    strategy: str
    action: ActionDict | None
    report: ValidationReport


@dataclass(frozen=True)
class FallbackOutcome:
    action: ActionDict | None  # the validated action, or None when every attempt failed
    attempts: tuple[FallbackAttempt, ...]


class FallbackPolicy:
    def __init__(self, world: WorldMap, validator: Validator, max_attempts: int = 3) -> None:
        self._world = world
        self._validator = validator
        self._max_attempts = max_attempts

    def choose(self, obs: Observation, memory: VisibleMemory, suggestion: str | None) -> FallbackOutcome:
        attempts: list[FallbackAttempt] = []
        for strategy, action in self._candidates(obs, memory, suggestion):
            if len(attempts) == self._max_attempts:
                break
            if action is None:
                report = ValidationReport(False, "structure", "E_NO_CANDIDATE", "suggestion is not an action")
            else:
                report = self._validator.validate(action)
            attempts.append(FallbackAttempt(strategy, action, report))
            if report.valid:
                return FallbackOutcome(report.action, tuple(attempts))
        return FallbackOutcome(None, tuple(attempts))

    def _candidates(
        self, obs: Observation, memory: VisibleMemory, suggestion: str | None
    ) -> Iterator[tuple[str, ActionDict | None]]:
        if suggestion:
            action = suggestion_to_action(suggestion, obs, self._world)
            # Visible state check: re-inspecting an inspected room is legal but can never help, so it is skipped.
            if not (action == _inspect() and obs.location in memory.inspected):
                yield "critic_suggestion", action
        yield "planner", plan_next_action(obs, memory, self._world)
        yield "safe", safe_action(obs, memory)


# ---------------------------------------------------------------------- attempt 1: the Critic's suggestion

_DIRECTION = r"(north|south|east|west)"
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unlock", re.compile(rf"\b(?:unlock|open|use)\b[^.;]*?\b(\w+_key)\b[^.;]*?\b{_DIRECTION}\b")),
    ("unlock_door_first", re.compile(rf"\b(?:unlock|open)\b[^.;]*?\b{_DIRECTION}\b[^.;]*?\b(\w+_key)\b")),
    ("pick_up", re.compile(r"\b(?:pick(?:\s+up)?|take|grab|collect|get|use)\b[^.;]*?\b(\w+_key)\b")),
    ("move", re.compile(rf"\b(?:move|go|walk|head|travel|return|continue)\b[^.;]*?\b{_DIRECTION}\b")),
    (
        "move_to",
        re.compile(
            r"\b(?:move|go|walk|head|travel|return|continue)\b\s+(?:back\s+)?(?:to|into)\s+(?:the\s+)?(\w+)"
        ),
    ),
    ("inspect", re.compile(r"\b(?:inspect|search|examine|look)\b")),
)


def suggestion_to_action(text: str, obs: Observation, world: WorldMap) -> ActionDict | None:
    """Best-effort reading of a free-text suggestion; the earliest action verb in the text wins."""
    payload, _ = extract_json_object(text)
    if payload is not None and "action" in payload:
        return payload
    lowered = text.lower()
    for room in world.rooms:
        lowered = lowered.replace(room.replace("_", " "), room)
    matches = [
        (m.start(), rank, kind, m) for rank, (kind, rx) in enumerate(_PATTERNS) if (m := rx.search(lowered))
    ]
    for _, _, kind, match in sorted(matches, key=lambda item: (item[0], item[1])):
        if (action := _to_action(kind, match, obs, world)) is not None:
            return action
    return None


def _to_action(kind: str, match: re.Match[str], obs: Observation, world: WorldMap) -> ActionDict | None:
    if kind == "unlock":
        return _use(match.group(1), match.group(2))
    if kind == "unlock_door_first":
        return _use(match.group(2), match.group(1))
    if kind == "pick_up":
        return _use(match.group(1), "inventory")
    if kind == "move":
        return _move(Direction(match.group(1)))
    if kind == "move_to":
        direction = world.direction_to(obs.location, match.group(1))
        return _move(direction) if direction else None
    return _inspect()


# ---------------------------------------------------------------------- attempt 2: planner over visible knowledge


def plan_next_action(obs: Observation, memory: VisibleMemory, world: WorldMap) -> ActionDict:
    """Greedy plan: inspect a new room, take a visible key, open a door we can open, else walk (BFS) towards
    the exit, then towards a room where a key was seen, then towards the nearest uninspected room."""
    room = obs.location
    if room not in memory.inspected:
        return _inspect()
    for obj in obs.objects:
        if obj.type == "key":
            return _use(obj.id, "inventory")
    for direction, key in obs.locked_exits.items():
        if key in obs.inventory:
            return _use(key, direction)

    held = set(obs.inventory)
    remaining_keys = {r for k, r in memory.keys_seen.items() if k not in held}
    goals = (
        {EXIT_ROOM},
        remaining_keys,
        {r for r in world.rooms if r not in memory.inspected and r != EXIT_ROOM},
    )
    for targets in goals:
        if (first := _first_step(room, targets, held, memory, world)) is not None:
            return _move(first)
    return _inspect()


def _first_step(
    start: str, targets: set[str], held: set[str], memory: VisibleMemory, world: WorldMap
) -> Direction | None:
    """First move of a shortest path from ``start`` to any target, through doors that are open or openable."""
    queue: deque[tuple[str, Direction | None]] = deque([(start, None)])
    seen = {start}
    while queue:
        room, first = queue.popleft()
        if room in targets and first is not None:
            return first
        for direction, passage in world.links(room).items():
            nxt = passage.other_side(room)
            locked = passage.key is not None and passage.id not in memory.unlocked
            if nxt in seen or (locked and passage.key not in held):
                continue
            seen.add(nxt)
            queue.append((nxt, first or direction))
    return None


# ---------------------------------------------------------------------- attempt 3: always legal


def safe_action(obs: Observation, memory: VisibleMemory) -> ActionDict:
    open_exits = [Direction(d) for d in obs.exits if d not in obs.locked_exits]
    fresh = [d for d in open_exits if obs.exits[d] not in memory.visited]
    if fresh or open_exits:
        return _move((fresh or open_exits)[0])
    return _inspect()


# ---------------------------------------------------------------------- action builders


def _move(direction: Direction) -> ActionDict:
    return {"action": "move", "parameters": {"direction": direction.value}}


def _inspect() -> ActionDict:
    return {"action": "inspect", "parameters": {}}


def _use(object_id: str, target_id: str) -> ActionDict:
    return {"action": "use", "parameters": {"object_id": object_id, "target_id": target_id}}
