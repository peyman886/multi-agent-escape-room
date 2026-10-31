"""The paired-run protocol of the brief (section 9) and the files it produces.

For each pair seed both systems run once with the same generation settings, environment, action cap and token
budget. The order inside a pair alternates (odd pairs start with the two-agent system) so that warm-up effects
do not favour one system. Output directory layout::

    <results_dir>/<provider>/
        manifest.json        config snapshot, model/device/library versions, protocol
        raw_results.jsonl    every event of every episode (+ one "episode_end" line with the summary)
        episodes/<run>.json  summary + executed history of one episode (used by the web replay)
        summary.csv          one row per episode
        aggregate.json       per-system statistics, paired differences and win counts
"""

from __future__ import annotations

import csv
import json
import platform
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from escape_room.config import AppConfig
from escape_room.llm import LLMClient
from escape_room.metrics import aggregate
from escape_room.runner import EpisodeRecord, EpisodeSpec, System, run_episode

SUMMARY_COLUMNS = (
    "run_id",
    "pair",
    "system",
    "seed",
    "provider",
    "model",
    "reached_exit",
    "clues",
    "invalid",
    "reward",
    "end_reason",
    "actions_executed",
    "actions_producer",
    "actions_revision",
    "actions_fallback",
    "proposals",
    "revisions",
    "invalid_structural",
    "invalid_legality",
    "invalid_rate",
    "critic_reviews",
    "critic_approved",
    "critic_rejected_valid",
    "critic_approved_invalid",
    "critic_parse_errors",
    "fallback_invocations",
    "fallback_invalid_tries",
    "llm_calls",
    "llm_calls_producer",
    "llm_calls_critic",
    "tokens_in",
    "tokens_out",
    "tokens_total",
    "runtime_s",
    "repeated_inspects",
    "oscillations",
    "success_without_fallback",
)


def pair_order(pair: int) -> tuple[System, System]:
    return ("two_agent", "baseline") if pair % 2 == 1 else ("baseline", "two_agent")


def run_experiment(
    config: AppConfig,
    provider: str,
    client: LLMClient,
    out_dir: Path,
    seeds: list[int] | None = None,
    progress: Callable[[EpisodeRecord], None] | None = None,
) -> dict[str, Any]:
    seeds = seeds or config.experiment.pair_seeds
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "episodes").mkdir(exist_ok=True)
    _write_json(out_dir / "manifest.json", manifest(config, provider, client, seeds))

    summaries: list[dict[str, Any]] = []
    with (out_dir / "raw_results.jsonl").open("w", encoding="utf-8") as raw:
        for pair, seed in enumerate(seeds, start=1):
            for system in pair_order(pair):
                spec = EpisodeSpec(f"p{pair}-{system}-s{seed}", system, seed, pair, provider)
                record = run_episode(spec, client, config)
                for event in record.events:
                    raw.write(json.dumps(event, ensure_ascii=False) + "\n")
                raw.flush()
                _write_json(
                    out_dir / "episodes" / f"{spec.run_id}.json",
                    {"summary": record.summary, "history": record.history},
                )
                summaries.append(record.summary)
                if progress:
                    progress(record)

    write_summary_csv(out_dir / "summary.csv", summaries)
    result = aggregate(summaries)
    _write_json(out_dir / "aggregate.json", result)
    return result


def write_summary_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(summaries, key=lambda s: (s["pair"], s["system"])))


def load_summaries(out_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(p.read_text(encoding="utf-8"))["summary"]
        for p in sorted((out_dir / "episodes").glob("*.json"))
    ]


def manifest(config: AppConfig, provider: str, client: LLMClient, seeds: list[int]) -> dict[str, Any]:
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "provider": provider,
        "model": client.describe(),
        "config": config.model_dump(mode="json"),
        "protocol": {
            "pair_seeds": seeds,
            "order": "odd pairs: two_agent first; even pairs: baseline first",
            "call_seed": "sha256(pair_seed|step|role|attempt) mod (2^31-1)",
        },
        "libraries": {
            name: _version(name)
            for name in (
                "langgraph",
                "langchain-core",
                "pydantic",
                "openai",
                "torch",
                "transformers",
                "tokenizers",
            )
        },
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def _version(name: str) -> str | None:
    try:
        return version(name)
    except Exception:
        return None


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
