from __future__ import annotations

import pytest

from escape_room.contracts import parse_action
from escape_room.environment import IllegalActionError, MansionEnv, RuleCode
from escape_room.world import ITEM_PLACEMENT, WORLD, Direction


def act(env: MansionEnv, payload: dict) -> object:
    return env.step(parse_action(payload))


def move(d: str) -> dict:
    return {"action": "move", "parameters": {"direction": d}}


INSPECT = {"action": "inspect", "parameters": {}}


def use(obj: str, target: str = "inventory") -> dict:
    return {"action": "use", "parameters": {"object_id": obj, "target_id": target}}


# Reference route through the study (11 actions, 3 clues, R = 130).
ROUTE = [
    move("north"),
    move("west"),
    INSPECT,
    move("north"),
    INSPECT,
    use("silver_key"),
    use("silver_key", "east"),
    move("east"),
    move("east"),
    INSPECT,
    move("north"),
]


def test_map_matches_the_figure_of_the_brief() -> None:
    assert WORLD.passage("entrance", Direction.NORTH).other_side("entrance") == "central_hall"
    assert WORLD.passage("gallery", Direction.NORTH).other_side("gallery") == "exit"
    assert WORLD.passage("kitchen", Direction.NORTH).key == "brass_key"
    assert WORLD.passage("storage", Direction.WEST).key == "silver_key"
    assert len(WORLD.rooms) == 8 and sum(p.key is not None for p in WORLD.passages) == 2


def test_initial_observation_has_the_required_fields_and_no_objects() -> None:
    obs = MansionEnv().observe()
    assert (
        obs.location == "entrance" and obs.inventory == [] and obs.objects == [] and obs.goal == "reach_exit"
    )
    assert obs.exits == {"north": "central_hall"} and obs.locked_exits == {}


def test_reference_route_reaches_the_exit_with_three_clues() -> None:
    env = MansionEnv()
    results = [act(env, a) for a in ROUTE]
    assert results[-1].reached_exit and env.done
    assert sum(r.reward for r in results) == 100 + 3 * 10


def test_environment_is_deterministic() -> None:
    def trace() -> list[tuple[str, int]]:
        env = MansionEnv()
        return [(r.message, r.reward) for r in (act(env, a) for a in ROUTE)]

    assert trace() == trace()


def test_objects_are_hidden_until_the_room_is_inspected() -> None:
    env = MansionEnv()
    act(env, move("north"))
    act(env, move("west"))
    assert env.observe().objects == []
    act(env, INSPECT)
    assert {o.id for o in env.observe().objects} == {i.id for i in ITEM_PLACEMENT["library"]}


def test_clue_is_rewarded_only_the_first_time() -> None:
    env = MansionEnv()
    act(env, move("north"))
    act(env, move("west"))
    assert act(env, INSPECT).reward == 10
    assert act(env, INSPECT).reward == 0


def test_locked_door_blocks_until_unlocked_from_either_side() -> None:
    env = MansionEnv()
    for a in [move("north"), move("west"), move("north"), INSPECT, use("silver_key")]:
        act(env, a)
    with pytest.raises(IllegalActionError) as err:
        act(env, move("east"))
    assert err.value.violation.code is RuleCode.LOCKED
    result = act(env, use("silver_key", "storage"))  # a room id works as target too
    assert result.unlocked == "storage|study"
    act(env, move("east"))
    assert act(env, move("west")).observation.location == "study"  # open in both directions
    assert "silver_key" in env.observe().inventory  # the key is not consumed


def test_collected_key_leaves_the_room_and_enters_the_inventory() -> None:
    env = MansionEnv()
    for a in [move("north"), move("west"), INSPECT, use("brass_key", "")]:
        act(env, a)
    obs = env.observe()
    assert obs.inventory == ["brass_key"] and [o.id for o in obs.objects] == ["clue_library"]


def test_exact_wilcoxon() -> None:
    from escape_room.metrics import wilcoxon_p

    assert wilcoxon_p([1, 2, 3, 4, 5]) == 0.0625  # the smallest two-sided p with five pairs
    assert wilcoxon_p([3] * 10) == round(2 / 2**10, 4)
    assert wilcoxon_p([0, 0]) is None
