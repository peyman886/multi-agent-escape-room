# Multi-Agent Escape Room — Producer–Critic on LangGraph

Multi-Agent Systems, HW1 (IUST, 1405–1406). Two LLM agents with different roles decide, one action at a time, how to
escape a deterministic eight-room text-adventure mansion:

* **Producer** proposes the next action as JSON (`action` + `parameters`);
* **Validator** checks the JSON structure and the action's legality in the current state;
* **Critic** reviews the proposal strategically, seeing the Validator report (`issue`, `reason`, `suggestion`, `approved`);
* a rejected proposal gets **one revision**; if that fails too, a rule-based **Fallback Policy** (≤ 3 validated tries) acts.

The system is compared with a **Baseline** (the same graph without the Critic) over paired runs. One model serves
both agents in both systems: **Qwen3-4B-Instruct-2507** (non-thinking, 8-bit GGUF) on a local Ollama server on the
laptop GPU.

| Deliverable (brief §11) | Where |
|---|---|
| Source code (nodes, environment, validator, both agents) | [`src/escape_room/`](src/escape_room) |
| `README.md`, `requirements.txt`, model + experiment config | this file, [`requirements.txt`](requirements.txt), [`config.json`](config.json) |
| Technical report | [`report/report.html`](report/report.html) → `report/report.pdf` |
| Demo | `escape-room play` (terminal) and the web app (`/play` live, `/episodes` replay) |
| Raw data (messages, actions, states, errors, reward, tokens) | [`experiments/results/<provider>/raw_results.jsonl`](experiments/results) + `episodes/*.json` |
| Baseline analysis | `experiments/results/<provider>/summary.csv`, `aggregate.json`, report §6–7, web `/results` |

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/) (Python 3.12 is installed by uv), Docker Desktop (for the Ollama
model server; WSL2 backend + NVIDIA driver for the GPU), and for the web app Node 24 + pnpm.

```bash
uv sync                                                          # Python deps (+ CUDA torch, default group `gpu`)
docker compose up -d ollama                                      # model server on the GPU, port 11434
docker compose exec ollama ollama pull qwen3:4b-instruct-2507-q8_0   # ~4.3 GB, once
```

```bash
uv run escape-room play --system two_agent --seed 7     # one narrated episode
uv run escape-room tune                                 # sampling grid search on the tuning seeds (101, 202, 303)
uv run escape-room experiment                           # the paired runs -> experiments/results/qwen3-4b-ollama/
uv run escape-room summarize experiments/results/qwen3-4b-ollama
uv run escape-room optimal                              # reference routes with full knowledge
```

The first run also downloads the model's tokenizer (`Qwen/Qwen3-4B-Instruct-2507`, a few MB) from Hugging Face; it
renders and counts every prompt. If a download stalls, set `HF_HUB_DISABLE_XET=1` in your shell.

### Web app (live demo, replay, results, Persian code documentation)

```bash
uv run escape-room serve                # API on :8000 (live episodes over Server-Sent Events)
pnpm --dir web install
pnpm --dir web dev                      # http://localhost:3000
```

### Docker

```bash
docker compose up -d --build            # ollama (GPU) on :11434, api on :8000, web on :3000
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
* **Limits** 30 executed actions and 60,000 tokens (input + output of every model call, equal for both systems; the
  course staff allowed raising the brief's 30,000) per episode; the budget is checked *before* each call so it can
  never be exceeded. Input tokens are counted exactly with the model's own chat template.
* **Fallback** (zero tokens): Critic suggestion → planner over visible knowledge → safe action, each validated.
* **Seeds** — every call is seeded with `sha256(pair_seed|step|role|attempt)`, so both systems in a pair draw the
  same random numbers for the same call.

Every non-obvious choice is recorded in [`docs/DECISIONS.md`](docs/DECISIONS.md); the progress log is in
[`docs/PLAN.md`](docs/PLAN.md).

## Results

Final evaluation: 10 paired runs on seeds never used during development (7, 17, …, 97); identical model, settings,
budget and action cap within each pair; `temperature 0.7, top_p 0.8, top_k 20, min_p 0` (Qwen's recommended
non-thinking values, which tied for best in the grid search on the tuning seeds).

| Qwen3-4B-Instruct-2507, local GPU | Baseline | Two-agent |
|---|---|---|
| Reached the exit | 0 / 10 | 10 / 10 |
| Reward R | −115.0 ± 0.0 | 114.5 ± 1.6 |
| Clues found | 1.0 | 4.0 |
| Actions executed | 30.0 | 17.2 ± 0.6 |
| Invalid-proposal rate (pooled) | 45.5 % | 22.8 % |
| Tokens per episode | 36,856 | 32,570 ± 1,994 |
| Distinct trajectories | 1 | 2 |

Why: in the kitchen the Producer keeps proposing the locked north door; with only the Validator's feedback its
revision falls back to `inspect`, which is legal, so the baseline repeats it until the 30-action cap (250 rejected
proposals and 250 repeat inspections over 10 episodes). The Critic rejects that legal-but-wasteful revision; the
fallback then moves on (12 times with the Critic's own suggestion, 31 times with the planner) and the episode ends
at the exit with all four clues.

How much evidence this is: the model's decisions are close to deterministic (sampling works, but these short game
decisions are so peaked that different seeds reach the same text), so the ten pairs are one baseline trajectory and
two two-agent trajectories. No paired significance test is claimed. Final run and tuning grid together contain two
distinct baseline trajectories (one escapes) and three two-agent trajectories (all escape); the tuning seeds were
used during development, so they are optimistic for the two-agent system. Ablation
([`experiments/ablation_producer_criteria.py`](experiments/ablation_producer_criteria.py)): a baseline whose Producer
prompt carries the Critic's evaluation criteria still loops in all 10 episodes (four distinct trajectories), so the
baseline does not fail for lack of knowledge — the loop is broken by a separate step that can reject a legal action.

## Configuration — `config.json`

| Section | Keys |
|---|---|
| `game` | `max_actions` 30, `token_budget` 60000, `max_revisions` 1, `fallback_attempts` 3, `history_window` 4, `recursion_limit` |
| `generation` | `temperature`, `top_p` (chosen by `tune`), `top_k` 20, `min_p` 0, `repetition_penalty` 1.0, `max_new_tokens` (producer 64, critic 160) |
| `providers` | `qwen3-4b-ollama` (default: Ollama, Q8_0 GGUF) and `qwen3-4b-transformers` (same model in-process, for GPUs with ≥ 16 GB) |
| `experiment` | `default_provider`, `pair_seeds` (10 pairs: 7, 17, …, 97), `results_dir` |
| `tuning` | `seeds` (101, 202, 303 — never used for the reported pairs) and the `grid` searched by `tune` |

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
  llm/                      LLMClient protocol, token budget, chat template, Ollama / transformers / OpenAI clients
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
