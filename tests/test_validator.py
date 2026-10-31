from __future__ import annotations

import json

import pytest

from escape_room.contracts import parse_action
from escape_room.environment import MansionEnv
from escape_room.validator import Validator, extract_json_object
from escape_room.world import ITEM_PLACEMENT


def env_after(*payloads: dict) -> MansionEnv:
    env = MansionEnv()
    for p in payloads:
        env.step(parse_action(p))
    return env


N = {"action": "move", "parameters": {"direction": "north"}}
W = {"action": "move", "parameters": {"direction": "west"}}
INSPECT = {"action": "inspect", "parameters": {}}


def use(obj: str, target: str = "inventory") -> dict:
    return {"action": "use", "parameters": {"object_id": obj, "target_id": target}}


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("go north please", "E_JSON"),
        ('{"action": "move", "parameters": {"direction": "north"', "E_JSON"),
        ('["move"]', "E_JSON"),
        ('{"action": "jump", "parameters": {}}', "E_SCHEMA"),
        ('{"action": "move", "parameters": {"direction": "up"}}', "E_SCHEMA"),
        ('{"action": "move", "parameters": {"direction": "North"}}', "E_SCHEMA"),
        ('{"action": "move", "parameters": {}}', "E_SCHEMA"),
        ('{"action": "inspect", "parameters": {"room": "hall"}}', "E_SCHEMA"),
        ('{"action": "inspect", "parameters": {}, "why": "curious"}', "E_SCHEMA"),
        ('{"action": "use", "parameters": {"object_id": 7, "target_id": "inventory"}}', "E_SCHEMA"),
        ('{"action": "move", "parameters": {"direction": "south"}}', "E_NO_PASSAGE"),
        (
            '{"action": "use", "parameters": {"object_id": "brass_key", "target_id": "inventory"}}',
            "E_NOT_VISIBLE",
        ),
        (
            '{"action": "use", "parameters": {"object_id": "brass_key", "target_id": "north"}}',
            "E_NOT_IN_INVENTORY",
        ),
        ('{"action": "use", "parameters": {"object_id": "brass_key", "target_id": "attic"}}', "E_BAD_TARGET"),
    ],
)
def test_rejections_at_the_entrance(text: str, code: str) -> None:
    report = Validator(MansionEnv()).validate_text(text)
    assert not report.valid and report.code == code
    assert report.stage == ("structure" if code.startswith("E_JSON") or code == "E_SCHEMA" else "legality")


def test_valid_actions_are_normalised() -> None:
    report = Validator(MansionEnv()).validate_text(
        '```json\n{"action": "move", "parameters": {"direction": "north"}}\n```'
    )
    assert report.valid and report.action == N


def test_door_rules() -> None:
    env = env_after(
        N,
        W,
        INSPECT,
        use("brass_key"),
        {"action": "move", "parameters": {"direction": "east"}},
        {"action": "move", "parameters": {"direction": "east"}},
    )  # kitchen, carrying brass_key
    v = Validator(env)
    assert v.validate(N).code == "E_LOCKED"
    assert v.validate(use("brass_key", "west")).code == "E_NOT_LOCKED"
    assert v.validate(use("brass_key", "north")).valid
    assert v.validate(use("brass_key")).code == "E_ALREADY_HELD"


def test_wrong_key_and_clue_use() -> None:
    env = env_after(N, W, INSPECT, use("brass_key"), N, INSPECT, use("silver_key"))  # study, both keys
    v = Validator(env)
    assert v.validate(use("brass_key", "east")).code == "E_WRONG_KEY"
    assert v.validate(use("clue_study")).code == "E_NOT_USABLE"
    assert v.validate(use("silver_key", "east")).valid


def test_messages_never_name_objects_of_uninspected_rooms() -> None:
    hidden = [
        i.id for room in ("study", "kitchen", "gallery") for i in ITEM_PLACEMENT[room] if i.type == "clue"
    ]
    env = env_after(N, W)  # library, not inspected
    v = Validator(env)
    for probe in [use("silver_key"), use("clue_study"), use("brass_key"), use("brass_key", "north")]:
        echoed = str(probe["parameters"]["object_id"])
        message = v.validate(probe).message.replace(echoed, "<probe>")  # repeating the probe's own id is fine
        assert not any(h in message for h in hidden)
        assert "study" not in message


def test_extract_json_object() -> None:
    assert extract_json_object('noise {"a": 1} tail') == ({"a": 1}, None)
    assert extract_json_object("nothing")[0] is None
    assert json.dumps(extract_json_object('{"a": {"b": [1, 2]}}')[0]) == '{"a": {"b": [1, 2]}}'
