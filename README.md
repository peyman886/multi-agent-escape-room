# Multi-Agent Escape Room — Producer–Critic on LangGraph

Multi-Agent Systems, HW1 (IUST, 1405–1406). Two LLM agents with different roles decide, one action at a time, how to
escape a deterministic eight-room text-adventure mansion:

* **Producer** proposes the next action as JSON (`action` + `parameters`);
* **Validator** checks the JSON structure and the action's legality in the current state;
* **Critic** reviews the proposal strategically, seeing the Validator report (`issue`, `reason`, `suggestion`, `approved`);
* a rejected proposal gets **one revision**; if that fails too, a rule-based **Fallback Policy** (≤ 3 validated tries) acts.

The system is compared with a **Baseline** (the same graph without the Critic) over 5 paired runs with
**Qwen2.5-1.5B-Instruct** running locally on the GPU, plus a supplementary set through the AvalAI API.

| Deliverable (brief §11) | Where |
|---|---|
| Source code (nodes, environment, validator, both agents) | [`src/escape_room/`](src/escape_room) |
| `README.md`, `requirements.txt`, model + experiment config | this file, [`requirements.txt`](requirements.txt), [`config.json`](config.json) |
| Technical report | [`report/report.html`](report/report.html) → `report/report.pdf` |
| Demo | `escape-room play` (terminal) and the web app (`/play` live, `/episodes` replay) |
| Raw data (messages, actions, states, errors, reward, tokens) | [`experiments/results/<provider>/raw_results.jsonl`](experiments/results) + `episodes/*.json` |
| Baseline analysis | `experiments/results/<provider>/summary.csv`, `aggregate.json`, report §6–7, web `/results` |

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/) (Python 3.12 is installed by uv), and for the web app Node 24 + pnpm.
An NVIDIA GPU is optional (the local model runs on the CPU too, only slower).

```bash
uv sync                      # CUDA 12.6 torch (default group `gpu`)
# uv sync --no-group gpu --group cpu    -> CPU torch, for machines without an NVIDIA GPU
# uv sync --no-group gpu                -> API providers only, no torch
cp .env.example .env         # put AVALAI_API_KEY=... in it to use the API provider
```

```bash
uv run escape-room play --system two_agent --seed 11          # one narrated episode (local Qwen on the GPU)
uv run escape-room play --system baseline --provider gpt-4o-mini-avalai
uv run escape-room experiment                                  # 5 paired runs -> experiments/results/qwen2.5-1.5b-local/
uv run escape-room experiment --provider gpt-4o-mini-avalai   # supplementary API runs
uv run escape-room summarize experiments/results/qwen2.5-1.5b-local
uv run escape-room optimal                                     # reference routes with full knowledge
```

The first local run downloads `Qwen/Qwen2.5-1.5B-Instruct` (~3.1 GB) from Hugging Face. If the download stalls,
set `HF_HUB_DISABLE_XET=1` in your shell.

### Web app (live demo, replay, results, Persian code documentation)

```bash
uv run escape-room serve                # API on :8000 (live episodes over Server-Sent Events)
pnpm --dir web install
pnpm --dir web dev                      # http://localhost:3000
```

### Docker

```bash
docker compose up -d --build            # api (GPU) on :8000, web on :3000
docker compose run --rm api escape-room experiment
docker compose -f docker-compose.yml -f docker-compose.cpu.yml up -d --build   # no NVIDIA GPU
```

GPU containers need Docker Desktop with the WSL2 backend and a current NVIDIA driver (Windows), or
`nvidia-container-toolkit` (Linux).

## How it works

```
START → producer → validator → critic ─┬─ valid AND approved ─────────────→ execute ─┬→ producer (next action)
           ↑                           ├─ rejected, revision left → producer         └→ END
           └───────────────────────────┘─ rejected again → fallback (≤3 tries) → execute
```

* **One graph builder, two systems.** [`graph.py`](src/escape_room/graph.py) `build_graph(nodes, use_critic=...)`:
  the baseline only drops the `critic` node; every other node, prompt, budget and log is shared.
* **Partial observability by construction.** Agents receive only `MansionEnv.observe()`
  (`location`, `inventory`, `objects`, `goal` + the current room's exits); hidden item placement lives in the
  environment and never enters the graph state. A test checks that no prompt names an object of an uninspected room.
* **Map** — the figure of the brief, with north up and east right (the exit is north of the gallery):

  ```
                         [exit]
                            |
  [study] =silver= [storage] — [gallery]
     |                            ‖ brass
  [library] — [central hall] — [kitchen]
                   |
               [entrance]
  ```
* **Reward** `R = 100E + 10C − 5I`; I counts every rejected Producer proposal (initial or revision).
* **Limits** 30 executed actions and 30,000 tokens (input + output of every model call) per episode; the budget is
  checked *before* each call so it can never be exceeded.
* **Fallback** (zero tokens): Critic suggestion → planner over visible knowledge → safe action, each validated.
* **Seeds** — every call is seeded with `sha256(pair_seed|step|role|attempt)`, so both systems in a pair draw the
  same random numbers for the same call.

Every non-obvious choice is recorded in [`docs/DECISIONS.md`](docs/DECISIONS.md); the progress log is in
[`docs/PLAN.md`](docs/PLAN.md).

## Results

5 paired runs, identical settings within each pair (mean ± sd; full tables, charts and per-episode replays in the
report and the web app).

| Qwen2.5-1.5B-Instruct, local GPU | Baseline | Two-agent |
|---|---|---|
| Reached the exit | 2 / 5 | 0 / 5 |
| Reward R | −54.0 ± 89.1 | −32.0 ± 5.7 |
| Actions executed | 26.2 ± 5.2 | 16.8 ± 0.8 |
| Invalid-proposal rate (pooled) | 57.7 % | 25.2 % |
| Tokens per episode / per action | 23,464 / 896 | 29,743 / 1,770 |
| How episodes ended | 2 exit, 2 action cap, 1 budget | 5 token budget |

| gpt-4o-mini via AvalAI (supplementary) | Baseline | Two-agent |
|---|---|---|
| Reached the exit | 5 / 5 | 5 / 5 |
| Reward R | 97.0 ± 4.5 | 97.0 ± 4.5 |
| Tokens per episode | 8,327 | 17,500 |

Takeaways: with the 1.5B model the Critic halves the invalid-proposal rate, but mostly by steering the Producer to an
always-legal, useless repeat `inspect` (87 of its 105 rejections suggest it); at roughly twice the tokens per action,
every two-agent episode hits the shared 30k budget before the exit. A pilot run with a longer Critic prompt
(`experiments/results/qwen2.5-1.5b-local-pilot/`, DECISIONS D16) showed the opposite failure — a rubber-stamping Critic —
with the same outcome. With gpt-4o-mini both systems always escape and score the same; the Critic only adds cost.
n = 5 pairs supports descriptive statements only (minimum two-sided Wilcoxon p = 0.0625).

## Configuration — `config.json`

| Section | Keys |
|---|---|
| `game` | `max_actions` 30, `token_budget` 30000, `max_revisions` 1, `fallback_attempts` 3, `history_window` 4, `recursion_limit` |
| `generation` | `temperature` 0.3, `top_p` 0.8, `top_k` 20, `repetition_penalty` 1.0, `max_new_tokens` (producer 64, critic 128) |
| `providers` | `qwen2.5-1.5b-local` (transformers, fp16 on CUDA, no quantization) and `gpt-4o-mini-avalai` (OpenAI-compatible API) |
| `experiment` | `default_provider`, `pair_seeds` [11, 22, 33, 44, 55], `results_dir` |

Each results directory also stores a `manifest.json` with the config snapshot, GPU, dtype, quantization and library
versions of that run.

## Project layout

```
config.json                 model + experiment settings (the only place they live)
src/escape_room/
  world.py                  public map + hidden item placement
  environment.py            deterministic env, partial observation, rule checks
  contracts.py              JSON contracts: actions, critic review, observation (pydantic, strict)
  validator.py              structure + legality → ValidationReport
  memory.py                 visible-only knowledge summary used in prompts
  prompts.py                Producer / Critic prompt texts
  producer.py, critic.py    the two agents
  fallback_policy.py        rule-based fallback (suggestion → planner → safe)
  graph.py                  LangGraph StateGraph, nodes and routing
  runner.py                 one episode
  experiments.py, metrics.py, recorder.py   paired protocol, metrics, JSONL events
  llm/                      LLMClient protocol, token budget, transformers + OpenAI-compatible clients
  oracle.py                 full-knowledge reference routes (analysis only)
  api.py, cli.py            FastAPI (SSE) and Typer CLI
experiments/run_experiments.py   entry point named in the brief (calls the CLI)
experiments/results/        submitted results (one directory per provider)
tests/                      unit + graph tests with a scripted LLM (no GPU needed)
web/                        Next.js 16 front-end (Persian, RTL)
report/                     HTML report (+ PDF) and its build script
docker/, docker-compose*.yml
```

## Checks

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
pnpm --dir web lint && pnpm --dir web exec tsc --noEmit
```

## Use of AI tools

Before implementation a deep-research run was used to survey the literature, library versions and design options.
Its prompt and the resulting report are attached unchanged:
[`docs/research/research-prompt.md`](docs/research/research-prompt.md) and
[`docs/research/research-report.md`](docs/research/research-report.md). The final implementation decisions, including
where they differ from that report, are recorded in [`docs/DECISIONS.md`](docs/DECISIONS.md).
