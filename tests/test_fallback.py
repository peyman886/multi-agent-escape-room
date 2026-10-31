from __future__ import annotations

import pytest

from escape_room.contracts import InspectAction, parse_action
from escape_room.environment import MansionEnv
from escape_room.fallback_policy import FallbackPolicy, plan_next_action, suggestion_to_action
from escape_room.memory import VisibleMemory
from escape_room.validator import Validator
from escape_room.world import WORLD


def test_planner_alone_escapes_within_the_action_limit() -> None:
    env = MansionEnv()
    memory = VisibleMemory().observe(env.observe())
    for _ in range(30):
        action = parse_action(plan_next_action(env.observe(), memory, WORLD))
        result = env.step(action)
        memory = memory.observe(
            result.observation, inspected=isinstance(action, InspectAction), unlocked=result.unlocked
        )
        if result.reached_exit:
            break
    assert env.done


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Inspect the current room before moving", {"action": "inspect", "parameters": {}}),
        ("move north to reach the hall", {"action": "move", "parameters": {"direction": "north"}}),
        ("Go to the central hall", {"action": "move", "parameters": {"direction": "north"}}),
        (
            "use brass_key inventory",
            {"action": "use", "parameters": {"object_id": "brass_key", "target_id": "inventory"}},
        ),
        (
            "Unlock the east door with silver_key",
            {"action": "use", "parameters": {"object_id": "silver_key", "target_id": "east"}},
        ),
        ('{"action": "inspect", "parameters": {}}', {"action": "inspect", "parameters": {}}),
        ("think harder", None),
    ],
)
def test_suggestion_parsing(text: str, expected: dict | None) -> None:
    assert suggestion_to_action(text, MansionEnv().observe(), WORLD) == expected


def test_fallback_uses_the_suggestion_first_and_validates_every_try() -> None:
    env = MansionEnv()
    policy = FallbackPolicy(WORLD, Validator(env))
    memory = VisibleMemory().observe(env.observe())

    good = policy.choose(env.observe(), memory, "move north")
    assert [a.strategy for a in good.attempts] == ["critic_suggestion"] and good.action is not None

    # An illegal suggestion costs one try, then the planner answers (entrance not inspected -> inspect).
    bad = policy.choose(env.observe(), memory, "go south")
    assert [a.strategy for a in bad.attempts] == ["critic_suggestion", "planner"]
    assert bad.attempts[0].report.code == "E_NO_PASSAGE"
    assert bad.action == {"action": "inspect", "parameters": {}}

    baseline = policy.choose(env.observe(), memory, None)
    assert [a.strategy for a in baseline.attempts] == ["planner"]


def test_suggestion_to_reinspect_an_inspected_room_is_skipped() -> None:
    env = MansionEnv()
    env.step(parse_action({"action": "inspect", "parameters": {}}))
    memory = VisibleMemory().observe(env.observe(), inspected=True)
    outcome = FallbackPolicy(WORLD, Validator(env)).choose(env.observe(), memory, "inspect the room again")
    assert [a.strategy for a in outcome.attempts] == ["planner"]
    assert outcome.action == {"action": "move", "parameters": {"direction": "north"}}
