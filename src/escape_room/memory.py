"""What the system has *seen*: a compact, deterministic summary built only from observations.

It feeds the prompts (so the model does not have to re-read the whole history) and the fallback planner.
Because every field is derived from an :class:`Observation` or from an action the system executed itself,
nothing about an unvisited room can end up here.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from escape_room.contracts import Observation


class VisibleMemory(BaseModel):
    model_config = ConfigDict(frozen=True)

    visited: tuple[str, ...] = ()
    inspected: tuple[str, ...] = ()
    keys_seen: dict[str, str] = {}  # key id -> room where it was seen
    clues_found: tuple[str, ...] = ()
    unlocked: tuple[str, ...] = ()  # ids ("gallery|kitchen") of the doors this system unlocked

    def observe(
        self, obs: Observation, *, inspected: bool = False, unlocked: str | None = None
    ) -> VisibleMemory:
        """New memory after the system received ``obs`` (``inspected``/``unlocked`` describe the action taken)."""
        keys = dict(self.keys_seen)
        for obj in obs.objects:
            if obj.type == "key":
                keys.setdefault(obj.id, obs.location)
        clues = self.clues_found + tuple(
            o.id for o in obs.objects if o.type == "clue" and o.discovered and o.id not in self.clues_found
        )
        return VisibleMemory(
            visited=_add(self.visited, obs.location),
            inspected=_add(self.inspected, obs.location) if inspected else self.inspected,
            keys_seen=keys,
            clues_found=clues,
            unlocked=_add(self.unlocked, unlocked) if unlocked else self.unlocked,
        )

    def to_prompt(self) -> str:
        keys = ", ".join(f"{k} (seen in {room})" for k, room in self.keys_seen.items()) or "none"
        return (
            f"visited: {', '.join(self.visited) or 'none'} | "
            f"inspected: {', '.join(self.inspected) or 'none'} | "
            f"keys seen: {keys} | clues found: {len(self.clues_found)} | "
            f"doors unlocked: {', '.join(u.replace('|', '<->') for u in self.unlocked) or 'none'}"
        )


def _add(items: tuple[str, ...], item: str) -> tuple[str, ...]:
    return items if item in items else (*items, item)
