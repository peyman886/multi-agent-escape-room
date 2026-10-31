"""The interaction cycle with a scripted model: every route of the graph, both systems, budget and leaks."""

from __future__ import annotations

import json
import re

from conftest import ScriptedClient, is_critic
from escape_room.config import AppConfig
from escape_room.contracts import Observation
from escape_room.fallback_policy import plan_next_action
from escape_room.llm import ChatRequest
from escape_room.memory import VisibleMemory
from escape_room.runner import EpisodeSpec, run_episode
from escape_room.world import ITEM_PLACEMENT, WORLD

APPROVE = '{"reason": "fine", "issue": "", "suggestion": "", "approved": true}'
BAD_MOVE = '{"action": "move", "parameters": {"direction": "south"}}'  # illegal at the entrance
NEVER_LEGAL = '{"action": "use", "parameters": {"object_id": "ghost_key", "target_id": "inventory"}}'


def planner_reply(request: ChatRequest) -> str:
    """A 'perfect' producer: reads its own prompt (observation + memory) and answers with the planner's action."""
    obs = Observation.model_validate_json(re.search(r"Observation: (.*)", request.user).group(1))
    memory_line = re.search(r"Memory: (.*)", request.user).group(1)
    inspected = re.search(r"inspected: ([^|]*)", memory_line).group(1).strip()
    unlocked = re.search(r"doors unlocked: (.*)$", memory_line).group(1).strip()
    memory = VisibleMemory(
        inspected=tuple(r.strip() for r in inspected.split(",")) if inspected != "none" else (),
        unlocked=tuple(u.strip().replace("<->", "|") for u in unlocked.split(","))
        if unlocked != "none"
        else (),
    )
    return json.dumps(plan_next_action(obs, memory, WORLD))


def run(config: AppConfig, system: str, script, run_id: str = "t") -> tuple:
    client = ScriptedClient(script)
    record = run_episode(EpisodeSpec(run_id, system, pair_seed=11), client, config)  # type: ignore[arg-type]
    return record, client


def test_baseline_and_two_agent_reach_the_exit_with_a_good_producer(config: AppConfig) -> None:
    base, _ = run(config, "baseline", planner_reply)
    two, _ = run(config, "two_agent", lambda r: APPROVE if is_critic(r) else planner_reply(r))
    for record in (base, two):
        s = record.summary
        assert s["reached_exit"] and s["end_reason"] == "exit_reached" and s["invalid"] == 0
        assert s["reward"] == 100 + 10 * s["clues"]
    assert base.summary["actions_executed"] == two.summary["actions_executed"]
    assert two.summary["llm_calls_critic"] == two.summary["llm_calls_producer"]
    assert base.summary["llm_calls_critic"] == 0


def test_rejected_proposal_is_revised_once_and_the_penalty_stays(config: AppConfig) -> None:
    def script(request: ChatRequest) -> str:
        if is_critic(request):
            if "VALIDATOR: invalid" in request.user:
                return '{"reason": "no door there", "issue": "illegal", "suggestion": "move north", "approved": false}'
            return APPROVE
        if "previous proposal was rejected" in request.user:
            return planner_reply(request)
        return BAD_MOVE if "Actions used: 0 " in request.user else planner_reply(request)

    record, _ = run(config, "two_agent", script)
    first = record.history[0]
    assert first["source"] == "revision"
    assert [c["kind"] for c in first["cycle"]] == [
        "proposal",
        "validation",
        "critique",
        "proposal",
        "validation",
        "critique",
    ]
    assert record.summary["invalid"] == 1 and record.summary["revisions"] == 1
    assert record.summary["reward"] == 100 + 10 * record.summary["clues"] - 5


def test_fallback_runs_after_the_single_revision_and_is_logged_separately(config: AppConfig) -> None:
    def script(request: ChatRequest) -> str:
        if is_critic(request):
            return '{"reason": "bad", "issue": "illegal", "suggestion": "move north", "approved": false}'
        return NEVER_LEGAL

    record, _ = run(config, "two_agent", script)
    first = record.history[0]
    assert first["source"] == "fallback" and first["action_text"] == "move north"  # the critic's suggestion
    kinds = [e["kind"] for e in record.events]
    assert "fallback_attempt" in kinds
    s = record.summary
    assert (
        s["actions_fallback"] == s["actions_executed"] and s["invalid"] >= 2 * s["actions_executed"]
    )  # a budget stop can cut a turn short


def test_baseline_fallback_has_no_critic_suggestion(config: AppConfig) -> None:
    record, _ = run(config, "baseline", lambda r: NEVER_LEGAL)
    tries = [e for e in record.events if e["kind"] == "fallback_attempt"]
    assert tries and all(t["strategy"] != "critic_suggestion" for t in tries)


def test_critic_cannot_push_an_invalid_action_through(config: AppConfig) -> None:
    record, _ = run(config, "two_agent", lambda r: APPROVE if is_critic(r) else NEVER_LEGAL)
    assert record.summary["critic_approved_invalid"] > 0
    assert all(t["source"] == "fallback" for t in record.history)


def test_token_budget_stops_the_episode(config: AppConfig) -> None:
    small = config.model_copy(update={"game": config.game.model_copy(update={"token_budget": 2500})})
    record, _ = run(small, "two_agent", lambda r: APPROVE if is_critic(r) else planner_reply(r))
    s = record.summary
    assert s["end_reason"] == "token_budget" and s["tokens_total"] <= 2500


def test_prompts_never_reveal_unvisited_rooms(config: AppConfig) -> None:
    _, client = run(config, "two_agent", lambda r: APPROVE if is_critic(r) else planner_reply(r))
    clues = {room: [i.id for i in items if i.type == "clue"] for room, items in ITEM_PLACEMENT.items()}
    inspected: set[str] = set()
    for request in client.requests:
        memory_line = re.search(r"Memory: (.*)", request.user).group(1)
        inspected |= {r.strip() for r in re.search(r"inspected: ([^|]*)", memory_line).group(1).split(",")}
        for room, ids in clues.items():
            if room not in inspected:
                assert not any(i in request.user for i in ids), f"{room} leaked"
                assert f"seen in {room}" not in request.user
