"""Ablation: is the baseline a strawman because only the Critic knows the evaluation criteria?

Runs the baseline (no Critic) with a Producer prompt that also carries the Critic's criteria (legality, progress,
information, waste), on the same pair seeds and settings as the main evaluation. Everything else is unchanged.

    uv run python experiments/ablation_producer_criteria.py
    -> experiments/results/ablation/producer-criteria/{episodes/*.json, raw_results.jsonl, summary.csv}
"""

import json

from dotenv import load_dotenv

from escape_room.config import PROJECT_ROOT, load_config
from escape_room.experiments import write_summary_csv
from escape_room.llm import create_client
from escape_room.prompts import PromptBook
from escape_room.runner import EpisodeSpec, run_episode
from escape_room.world import WORLD


class CriteriaProducerPrompts(PromptBook):
    """Standard prompts, plus the Critic's evaluation criteria appended to the Producer's system prompt."""

    def __init__(self, max_actions: int, history_window: int) -> None:
        super().__init__(WORLD, max_actions, history_window)
        start = self.critic_system.index("Judge the proposal on:\n") + len("Judge the proposal on:\n")
        criteria = self.critic_system[start : self.critic_system.index("Approve a reasonable")]
        self.producer_system += "\nBefore answering, check your action against these criteria:\n" + criteria


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    config = load_config()
    name, provider = config.provider()
    client = create_client(provider, config.generation)
    out = config.results_path() / "ablation" / "producer-criteria"
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    summaries = []
    with (out / "raw_results.jsonl").open("w", encoding="utf-8") as raw:
        for pair, seed in enumerate(config.experiment.pair_seeds, start=1):
            spec = EpisodeSpec(f"p{pair}-baseline_criteria-s{seed}", "baseline", seed, pair, name)
            prompts = CriteriaProducerPrompts(config.game.max_actions, config.game.history_window)
            record = run_episode(spec, client, config, prompts=prompts)
            raw.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in record.events)
            (out / "episodes" / f"{spec.run_id}.json").write_text(
                json.dumps(
                    {"summary": record.summary, "history": record.history}, ensure_ascii=False, indent=2
                ),
                encoding="utf-8",
            )
            summaries.append(record.summary)
            s = record.summary
            print(
                f"{spec.run_id:<28} exit={s['reached_exit']!s:<5} R={s['reward']:>5} actions={s['actions_executed']}"
            )
    write_summary_csv(out / "summary.csv", summaries)


if __name__ == "__main__":
    main()
