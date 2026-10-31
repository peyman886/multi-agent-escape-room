"""Validator: the two checks the brief asks for, and nothing strategic.

1. **Structure** — the text contains one JSON object that matches the action contract (keys, types, enums).
2. **Legality** — the action is allowed in the current state (passage exists, door open, object held/visible).

It never judges whether an action is a good idea; that is the Critic's job.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Literal, Protocol

from pydantic import ValidationError

from escape_room.contracts import InspectAction, MoveAction, UseAction, action_to_dict, parse_action
from escape_room.environment import Violation

type GameAction = MoveAction | InspectAction | UseAction
type Stage = Literal["structure", "legality", "ok"]


class RuleChecker(Protocol):
    def check(self, action: GameAction) -> Violation | None: ...


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    stage: Stage
    code: str
    message: str
    action: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def summary(self) -> str:
        return "valid" if self.valid else f"invalid ({self.code}: {self.message})"


def extract_json_object(text: str) -> tuple[dict[str, object] | None, str | None]:
    """First JSON object in ``text`` (code fences and leading prose are tolerated, nothing is repaired)."""
    start = text.find("{")
    if start < 0:
        return None, "no JSON object in the reply"
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        return None, f"malformed JSON ({exc.msg} at char {exc.pos})"
    if not isinstance(value, dict):
        return None, "the JSON value is not an object"
    return value, None


class Validator:
    def __init__(self, rules: RuleChecker) -> None:
        self._rules = rules

    def validate_text(self, text: str) -> ValidationReport:
        payload, error = extract_json_object(text)
        if payload is None:
            return ValidationReport(False, "structure", "E_JSON", error or "invalid JSON")
        return self.validate(payload)

    def validate(self, payload: object) -> ValidationReport:
        try:
            action = parse_action(payload)
        except ValidationError as exc:
            return ValidationReport(False, "structure", "E_SCHEMA", _first_error(exc))
        violation = self._rules.check(action)
        if violation is not None:
            return ValidationReport(
                False, "legality", violation.code, violation.message, action_to_dict(action)
            )
        return ValidationReport(True, "ok", "OK", "legal action", action_to_dict(action))


def _first_error(exc: ValidationError) -> str:
    error = exc.errors(include_url=False)[0]
    where = ".".join(str(part) for part in error["loc"]) or "<root>"
    return f"{where}: {error['msg']}"
