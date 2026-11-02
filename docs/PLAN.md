# Implementation plan and progress log

Assignment: Multi-Agent Systems HW1 (IUST, 1405-1406) — Producer–Critic agents in LangGraph escape a
deterministic 8-room mansion; compare against a Producer-only baseline over 5 paired runs.
Deadline: 10 Aban 1405 (1 Nov 2026) 23:59, +48 h with 10 %/day penalty.

The checklist is ordered by dependency. Tick an item only when it is done **and** verified.

## Phase 0 — Groundwork
- [x] Read the brief (`docs/assignment/`) and the deep-research report (`docs/research/`).
- [x] Fix map directions from figure 1 of the brief → D1.
- [x] Inspect hardware: RTX 2080 Max-Q 8 GB (sm_75, no native bf16), i7-9750H, 32 GB RAM.
- [x] Tooling: uv 0.13 (Python 3.12), pnpm, Docker Desktop (WSL2 + NVIDIA runtime), gh (logged in).
- [x] Planning docs: this file and `docs/DECISIONS.md`.

## Phase 1 — Core engine (no LLM)
- [x] `world.py` — public map + hidden item placement.
- [x] `environment.py` — deterministic env, partial observation, rule checks.
- [x] `contracts.py` — JSON contracts (pydantic) for actions, observation, critic review.
- [x] `validator.py` — structure + legality, error codes, leak-free messages.
- [x] `memory.py` — visible-only knowledge used by prompts and the fallback planner.
- [x] `fallback_policy.py` — rule based: critic suggestion → planner → safe action (≤ 3 tries).
- [x] Unit tests: env determinism, every validator code, no-leak, fallback, optimal path.

## Phase 2 — Agents and graph
- [x] `llm/` — `LLMClient` protocol, token budget, local transformers client, OpenAI-compatible client.
- [x] `prompts.py`, `producer.py`, `critic.py`.
- [x] `graph.py` — one builder, `use_critic` flag → two-agent system and baseline share every node.
- [x] `recorder.py` + `metrics.py` — JSONL events, episode summary, failure-mode detectors.
- [x] Graph tests with a scripted fake LLM (revision path, fallback path, budget stop, baseline).

## Phase 3 — Experiments
- [x] Smoke test Qwen2.5-1.5B-Instruct on the GPU (load, one JSON generation, token count).
- [x] 5 paired runs (two-agent vs baseline) with the local model → `experiments/results/qwen2.5-1.5b-local/`.
- [x] Supplementary 5 paired runs through AvalAI (`gpt-4o-mini`).
- [x] `summary.csv`, `aggregate.json`, run manifest (versions, GPU, settings).

## Phase 4 — Product surface
- [x] CLI (`escape-room play | experiment | summarize | optimal | serve`).
- [x] FastAPI: live episode streaming (SSE) for the web demo.
- [x] Next.js app: overview, live play, episode replay, results dashboard, Persian code docs.
- [x] Docker: `api` (+GPU) and `web` images, `docker-compose.yml`.

## Phase 5 — Deliverables
- [x] HTML report (Persian, RTL-safe tables) → PDF.
- [x] README (run instructions), `requirements.txt` export, `config.json`.
- [x] Demo recording, submission zip `MA_HW1_Peyman_Naseri_405922512.zip`.
- [x] Private GitHub repository, pushed.

## Progress log
- 2026-10-31 — Phase 0 done. Map directions fixed (D1). Stack decided (D2–D6).
- 2026-10-31 — Phases 1–2 done: engine, validator, fallback, agents, graph; 43 tests green (ruff, mypy clean).
- 2026-10-31 — torch moved to a default dependency group (D14); one prompt iteration (D15) before official runs.
- 2026-10-31 — GPU smoke test: Qwen2.5-1.5B fp16 on the RTX 2080 Max-Q, ~1.1 s per call (47 calls in 54 s).
- 2026-10-31 — Supplementary AvalAI (gpt-4o-mini) 5 pairs done: 100 % success for both systems.
- 2026-10-31 — Web app (overview, live, replay, results, Persian docs) and Docker files written.
- 2026-10-31 — Pilot local run: two-agent 0/5 (all on the token budget, rubber-stamping Critic). Critic prompt compacted (D16).
- 2026-10-31 — Official local run: baseline reproduced the pilot exactly; two-agent 0/5, invalid rate 25 % vs 58 %,
  Critic suggests `inspect` in 87/105 rejections. API runs regenerated with the final Critic (both 5/5).
- 2026-10-31 — Report (HTML + PDF, 19 pages) built from the results; Docker images built, GPU visible in the api container.
- 2026-10-31 — Demo recorded (demo.mp4, 2:28, live GPU episode + replay + results); submission zip built and verified.
- 2026-11-01 — Switched both agents to Qwen3-4B-Instruct-2507 (Ollama, Q8_0) per the course staff (D17); budget 60k
  for both systems (D20); prompt roles separated (D18); sampling tuned on seeds 101/202/303 (D19).
- 2026-11-01 — Development fixes on the tuning seeds, one reverted (D21). Final evaluation, 10 fresh pairs (seeds 7–97):
  two-agent 10/10 escapes, R 114.5; baseline 0/10, R −115 (Wilcoxon p = 0.002). Tuning grid: 18/18 vs 4/18.
- 2026-11-01 — Report, web app, docs, README and demo regenerated from the new results.
- 2026-11-02 — Review: replaced p-values with distinct-trajectory counts (D22); added the producer-criteria ablation (0/10).
