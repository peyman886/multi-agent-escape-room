"""Static definition of the mansion.

Two kinds of knowledge live here and must not be confused:

* **Public** — rooms, passages and which key opens which locked door (``WORLD``). The brief says the rules,
  the goal and the map are known from the start, so prompts may show them.
* **Hidden** — which object lies in which room (``ITEM_PLACEMENT``). Only :class:`MansionEnv` reads it,
  and it reveals an object only after the agent inspects the room that holds it.

Directions follow the figure of the brief: north is up, east is right (see DECISIONS D1).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum


class Direction(StrEnum):
    NORTH = "north"
    SOUTH = "south"
    EAST = "east"
    WEST = "west"

    @property
    def opposite(self) -> Direction:
        return _OPPOSITE[self]


_OPPOSITE = {
    Direction.NORTH: Direction.SOUTH,
    Direction.SOUTH: Direction.NORTH,
    Direction.EAST: Direction.WEST,
    Direction.WEST: Direction.EAST,
}


class ItemType(StrEnum):
    KEY = "key"
    CLUE = "clue"


@dataclass(frozen=True)
class Item:
    id: str
    type: ItemType
    text: str


@dataclass(frozen=True)
class Room:
    id: str
    name: str
    description: str


@dataclass(frozen=True)
class Passage:
    """A two-way passage. ``direction`` is how to walk from ``a`` to ``b``; ``key`` locks it (None = open)."""

    a: str
    direction: Direction
    b: str
    key: str | None = None

    @property
    def id(self) -> str:
        return "|".join(sorted((self.a, self.b)))

    def other_side(self, room: str) -> str:
        return self.b if room == self.a else self.a


START_ROOM = "entrance"
EXIT_ROOM = "exit"
GOAL = "reach_exit"

ROOMS: tuple[Room, ...] = (
    Room("entrance", "Entrance", "A dusty entrance hall. The front door has sealed itself behind you."),
    Room(
        "central_hall", "Central hall", "A grand hall under a cold chandelier; corridors lead several ways."
    ),
    Room("library", "Library", "Tall bookshelves surround a reading desk."),
    Room("kitchen", "Kitchen", "An old kitchen full of copper pots."),
    Room("study", "Study", "A cramped study with an open writing cabinet."),
    Room("storage", "Storage", "Crates and broken furniture fill the storage room."),
    Room("gallery", "Gallery", "Portraits line the walls of the gallery."),
    Room("exit", "Exit", "Fresh air: the way out of the mansion."),
)

PASSAGES: tuple[Passage, ...] = (
    Passage("entrance", Direction.NORTH, "central_hall"),
    Passage("central_hall", Direction.WEST, "library"),
    Passage("central_hall", Direction.EAST, "kitchen"),
    Passage("library", Direction.NORTH, "study"),
    Passage("kitchen", Direction.NORTH, "gallery", key="brass_key"),
    Passage("study", Direction.EAST, "storage", key="silver_key"),
    Passage("storage", Direction.EAST, "gallery"),
    Passage("gallery", Direction.NORTH, "exit"),
)

# Hidden: never shown to an agent before the room is inspected.
ITEM_PLACEMENT: dict[str, tuple[Item, ...]] = {
    "library": (
        Item("brass_key", ItemType.KEY, "A heavy brass key."),
        Item("clue_library", ItemType.CLUE, "A torn page: 'Brass opens the kitchen's north door.'"),
    ),
    "kitchen": (Item("clue_kitchen", ItemType.CLUE, "Scratched on a pot: 'The gallery leads outside.'"),),
    "study": (
        Item("silver_key", ItemType.KEY, "A small silver key."),
        Item("clue_study", ItemType.CLUE, "A diary line: 'Silver opens the study's east door.'"),
    ),
    "gallery": (Item("clue_gallery", ItemType.CLUE, "A portrait caption: 'Freedom waits to the north.'"),),
}


class WorldMap:
    """Public, read-only map: rooms and two-way passages indexed by ``(room, direction)``."""

    def __init__(self, rooms: Iterable[Room], passages: Iterable[Passage]) -> None:
        self.rooms = {room.id: room for room in rooms}
        self.passages = tuple(passages)
        self._links: dict[tuple[str, Direction], Passage] = {}
        for passage in self.passages:
            self._links[(passage.a, passage.direction)] = passage
            self._links[(passage.b, passage.direction.opposite)] = passage

    def passage(self, room: str, direction: Direction) -> Passage | None:
        return self._links.get((room, direction))

    def links(self, room: str) -> dict[Direction, Passage]:
        """Passages leaving ``room``, in a fixed direction order (keeps every consumer deterministic)."""
        return {d: p for d in Direction if (p := self._links.get((room, d))) is not None}

    def direction_to(self, room: str, neighbour: str) -> Direction | None:
        return next((d for d, p in self.links(room).items() if p.other_side(room) == neighbour), None)

    def describe(self) -> str:
        """One line per passage, used verbatim in the agents' system prompts."""
        lines = []
        for p in self.passages:
            lock = f" [locked: needs {p.key}]" if p.key else ""
            lines.append(f"{p.a} --{p.direction}--> {p.b} (back: {p.direction.opposite}){lock}")
        return "\n".join(lines)


WORLD = WorldMap(ROOMS, PASSAGES)
