"""Command line: ``escape-room play | experiment | summarize | optimal | serve``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from escape_room.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, AppConfig, load_config
from escape_room.llm import create_client

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="Producer-Critic escape room on LangGraph."
)
console = Console()

ConfigOpt = Annotated[Path, typer.Option("--config", help="Path to config.json.")]
ProviderOpt = Annotated[str | None, typer.Option("--provider", "-p", help="Provider key in config.json.")]


def _setup(config_path: Path) -> AppConfig:
    load_dotenv(PROJECT_ROOT / ".env")
    return load_config(config_path)


@app.command()
def play(
    system: Annotated[str, typer.Option(help="two_agent or baseline.")] = "two_agent",
    seed: int = 11,
    provider: ProviderOpt = None,
    config_path: ConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Run one episode and narrate every step of the interaction cycle."""
    from escape_room.runner import EpisodeSpec, run_episode

    config = _setup(config_path)
    name, provider_cfg = config.provider(provider)
    with console.status(f"loading {provider_cfg.model} ..."):
        client = create_client(provider_cfg, config.generation)
    spec = EpisodeSpec(f"play-{system}-s{seed}", system, seed, provider=name)  # type: ignore[arg-type]
    record = run_episode(spec, client, config, listener=render_event)
    _print_summaries([record.summary])


@app.command()
def experiment(
    provider: ProviderOpt = None,
    seeds: Annotated[str | None, typer.Option(help="Comma separated pair seeds (default: config).")] = None,
    out: Annotated[
        Path | None, typer.Option(help="Output directory (default: <results_dir>/<provider>).")
    ] = None,
    config_path: ConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Run the paired protocol (two_agent vs baseline for every seed) and write all result files."""
    from escape_room.experiments import run_experiment

    config = _setup(config_path)
    name, provider_cfg = config.provider(provider)
    out_dir = out or config.results_path() / name
    with console.status(f"loading {provider_cfg.model} ..."):
        client = create_client(provider_cfg, config.generation)
    pair_seeds = [int(s) for s in seeds.split(",")] if seeds else None
    console.print(f"[bold]{name}[/] → {out_dir}")
    result = run_experiment(
        config,
        name,
        client,
        out_dir,
        pair_seeds,
        progress=lambda r: console.print(
            f"  {r.summary['run_id']:<26} reward={r.summary['reward']:>4}  exit={r.summary['reached_exit']!s:<5} "
            f"actions={r.summary['actions_executed']:>2}  tokens={r.summary['tokens_total']:>6}  "
            f"end={r.summary['end_reason']}"
        ),
    )
    _print_aggregate(result)


@app.command()
def summarize(
    results: Annotated[Path, typer.Argument(help="A results directory with episodes/*.json.")],
) -> None:
    """Rebuild summary.csv and aggregate.json from the stored episodes."""
    from escape_room.experiments import load_summaries, write_summary_csv
    from escape_room.metrics import aggregate

    summaries = load_summaries(results)
    write_summary_csv(results / "summary.csv", summaries)
    result = aggregate(summaries)
    (results / "aggregate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _print_summaries(summaries)
    _print_aggregate(result)


@app.command()
def optimal() -> None:
    """Shortest escape for every achievable reward, computed with full knowledge (reference only)."""
    from escape_room.oracle import best_routes

    table = Table("reward", "actions", "route")
    for score, route in best_routes().items():
        table.add_row(str(score), str(len(route)), " → ".join(route))
    console.print(table)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the API used by the web front-end (results + live episodes)."""
    import uvicorn

    load_dotenv(PROJECT_ROOT / ".env")
    uvicorn.run("escape_room.api:app", host=host, port=port)


# ---------------------------------------------------------------------- rendering

_STYLE = {
    "proposal": "cyan",
    "validation": "yellow",
    "critique": "magenta",
    "fallback_attempt": "red",
    "execution": "green",
    "budget_exhausted": "bold red",
    "fallback_failed": "bold red",
}


def render_event(event: dict[str, Any]) -> None:
    kind, style = event["kind"], _STYLE.get(event["kind"], "white")
    if kind == "proposal":
        label = "PRODUCER" if event["attempt"] == 0 else "PRODUCER (revision)"
        console.print(
            f"[{style}]{label:<20}[/] {event['text'].strip()}  [dim]{event['prompt_tokens']}+"
            f"{event['completion_tokens']} tok[/]"
        )
    elif kind == "validation":
        verdict = "[green]valid[/]" if event["valid"] else f"[red]{event['code']}[/] {event['message']}"
        console.print(f"[{style}]{'VALIDATOR':<20}[/] {verdict}")
    elif kind == "critique":
        verdict = "[green]approved[/]" if event["approved"] else "[red]rejected[/]"
        console.print(
            f"[{style}]{'CRITIC':<20}[/] {verdict} — {event['reason']}"
            + (f" | suggestion: {event['suggestion']}" if event["suggestion"] else "")
        )
    elif kind == "fallback_attempt":
        console.print(
            f"[{style}]{'FALLBACK':<20}[/] try {event['try']} ({event['strategy']}): "
            f"{json.dumps(event['candidate'])} → {'valid' if event['valid'] else event['code']}"
        )
    elif kind == "execution":
        console.rule(
            f"[{style}]step {event['step']} · {event['source']} · {event['message']} "
            f"(+{event['reward']}) · tokens {event['tokens_used']}",
            style=style,
        )
    elif kind in ("budget_exhausted", "fallback_failed"):
        console.print(f"[{style}]{kind}[/]")


def _print_summaries(summaries: list[dict[str, Any]]) -> None:
    table = Table(
        "run", "exit", "reward", "actions", "fallback", "invalid", "tokens", "calls", "time s", "end"
    )
    for s in summaries:
        table.add_row(
            s["run_id"],
            "✔" if s["reached_exit"] else "✘",
            str(s["reward"]),
            str(s["actions_executed"]),
            str(s["actions_fallback"]),
            str(s["invalid"]),
            str(s["tokens_total"]),
            str(s["llm_calls"]),
            str(s["runtime_s"]),
            s["end_reason"],
        )
    console.print(table)


def _print_aggregate(result: dict[str, Any]) -> None:
    table = Table("system", "success", "reward", "actions", "invalid rate", "tokens", "runtime s")
    for system, st in result["systems"].items():

        def ms(metric: str, st: dict[str, Any] = st) -> str:
            return f"{st[metric]['mean']:.2f} ± {st[metric]['std']:.2f}"

        table.add_row(
            system,
            f"{st['success_rate']:.0%}",
            ms("reward"),
            ms("actions_executed"),
            f"{st['pooled_invalid_rate']:.1%}",
            ms("tokens_total"),
            ms("runtime_s"),
        )
    console.print(table)


if __name__ == "__main__":
    app()
