"""Episode metrics and the failure-mode detectors used in the analysis.

Everything is computed from the event log and the executed history, never from the model's own claims.
"""

from __future__ import annotations

import itertools
import statistics
from collections.abc import Sequence
from typing import Any

from escape_room.environment import CLUE_REWARD, EXIT_REWARD

INVALID_PENALTY = 5


def reward(reached_exit: bool, clues: int, invalid: int) -> int:
    """R = 100·E + 10·C − 5·I (the brief, section 7)."""
    return EXIT_REWARD * int(reached_exit) + CLUE_REWARD * clues - INVALID_PENALTY * invalid


def summarize_episode(
    meta: dict[str, Any],
    final: dict[str, Any],
    events: Sequence[dict[str, Any]],
    tokens: dict[str, int],
    calls: dict[str, int],
    runtime_s: float,
) -> dict[str, Any]:
    def of(kind: str) -> list[dict[str, Any]]:
        return [e for e in events if e["kind"] == kind]

    proposals, validations, critiques = of("proposal"), of("validation"), of("critique")
    fallback_tries, executions = of("fallback_attempt"), of("execution")
    invalid_structural = sum(1 for v in validations if v["stage"] == "structure")
    invalid_legality = sum(1 for v in validations if v["stage"] == "legality")
    invalid = invalid_structural + invalid_legality
    valid_by_step_attempt = {(v["step"], v["attempt"]): v["valid"] for v in validations}
    sources = [e["source"] for e in executions]
    history = final["history"]

    return {
        **meta,
        "reached_exit": bool(final["reached_exit"]),
        "clues": final["clues"],
        "invalid": invalid,
        "reward": reward(final["reached_exit"], final["clues"], invalid),
        "end_reason": final["status"],
        "actions_executed": len(executions),
        "actions_producer": sources.count("producer"),
        "actions_revision": sources.count("revision"),
        "actions_fallback": sources.count("fallback"),
        "proposals": len(proposals),
        "revisions": sum(1 for p in proposals if p["attempt"] > 0),
        "invalid_structural": invalid_structural,
        "invalid_legality": invalid_legality,
        "invalid_rate": round(invalid / len(proposals), 4) if proposals else 0.0,
        "critic_reviews": len(critiques),
        "critic_approved": sum(1 for c in critiques if c["approved"]),
        "critic_rejected_valid": sum(
            1 for c in critiques if not c["approved"] and valid_by_step_attempt.get((c["step"], c["attempt"]))
        ),
        "critic_approved_invalid": sum(1 for c in critiques if c["approved_invalid"]),
        "critic_parse_errors": sum(1 for c in critiques if c["parse_error"]),
        "fallback_invocations": len({e["step"] for e in fallback_tries}),
        "fallback_invalid_tries": sum(1 for e in fallback_tries if not e["valid"]),
        "llm_calls": sum(calls.values()),
        "llm_calls_producer": calls.get("producer", 0),
        "llm_calls_critic": calls.get("critic", 0),
        "tokens_in": tokens["prompt"],
        "tokens_out": tokens["completion"],
        "tokens_total": tokens["prompt"] + tokens["completion"],
        "runtime_s": round(runtime_s, 2),
        "repeated_inspects": repeated_inspects(history),
        "oscillations": oscillations(history),
        "success_without_fallback": bool(final["reached_exit"]) and sources.count("fallback") == 0,
    }


def repeated_inspects(history: Sequence[dict[str, Any]]) -> int:
    """``inspect`` executed in a room that was already inspected."""
    inspected: set[str] = set()
    repeats = 0
    for turn in history:
        if turn["action"]["action"] == "inspect":
            room = turn["observation"]["location"]
            repeats += room in inspected
            inspected.add(room)
    return repeats


def oscillations(history: Sequence[dict[str, Any]]) -> int:
    """A→B→A walks: a move that returns to the room left by the previous move."""
    rooms = [t["observation"]["location"] for t in history if t["action"]["action"] == "move"]
    return sum(1 for i in range(2, len(rooms)) if rooms[i] == rooms[i - 2])


# ---------------------------------------------------------------------- aggregation over paired runs

AGGREGATED = (
    "reward",
    "actions_executed",
    "invalid",
    "invalid_rate",
    "tokens_total",
    "llm_calls",
    "runtime_s",
    "clues",
    "actions_fallback",
)


def aggregate(summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per-system descriptive statistics, plus paired differences (two_agent − baseline) and win counts."""
    systems: dict[str, dict[str, Any]] = {}
    for system in ("two_agent", "baseline"):
        rows = [s for s in summaries if s["system"] == system]
        if not rows:
            continue
        stats: dict[str, Any] = {
            "episodes": len(rows),
            "success_rate": sum(r["reached_exit"] for r in rows) / len(rows),
            "success_without_fallback_rate": sum(r["success_without_fallback"] for r in rows) / len(rows),
        }
        for metric in AGGREGATED:
            values = [float(r[metric]) for r in rows]
            stats[metric] = {
                "mean": round(statistics.fmean(values), 3),
                "std": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
                "min": min(values),
                "max": max(values),
            }
        proposals = sum(r["proposals"] for r in rows)
        stats["pooled_invalid_rate"] = (
            round(sum(r["invalid"] for r in rows) / proposals, 4) if proposals else 0.0
        )
        systems[system] = stats

    pairs = sorted({s["pair"] for s in summaries})
    paired: dict[str, Any] = {}
    for metric in AGGREGATED:
        diffs = []
        for pair in pairs:
            two = [s for s in summaries if s["pair"] == pair and s["system"] == "two_agent"]
            base = [s for s in summaries if s["pair"] == pair and s["system"] == "baseline"]
            if two and base:
                diffs.append(float(two[0][metric]) - float(base[0][metric]))
        if diffs:
            paired[metric] = {
                "diffs": diffs,
                "mean_diff": round(statistics.fmean(diffs), 3),
                "two_agent_higher": sum(d > 0 for d in diffs),
                "ties": sum(d == 0 for d in diffs),
                "baseline_higher": sum(d < 0 for d in diffs),
                "wilcoxon_p": wilcoxon_p(diffs),
            }
    return {"systems": systems, "paired": paired, "pairs": len(pairs)}


def wilcoxon_p(diffs: Sequence[float]) -> float | None:
    """Exact two-sided Wilcoxon signed-rank p-value (zero differences dropped, tied |d| get average ranks).

    Enumerates every sign assignment, which is exact and cheap for the few pairs of this protocol.
    """
    nonzero = [d for d in diffs if d != 0]
    if not nonzero:
        return None
    order = sorted(range(len(nonzero)), key=lambda i: abs(nonzero[i]))
    ranks = [0.0] * len(nonzero)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(nonzero[order[j + 1]]) == abs(nonzero[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    total = sum(ranks)
    observed = sum(r for r, d in zip(ranks, nonzero, strict=True) if d > 0)
    extreme = abs(observed - total / 2)
    hits = sum(
        1
        for signs in itertools.product((0, 1), repeat=len(ranks))
        if abs(sum(r for r, s in zip(ranks, signs, strict=True) if s) - total / 2) >= extreme - 1e-9
    )
    return round(hits / 2 ** len(ranks), 4)
