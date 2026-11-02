# Decision log

Short entries for every non-obvious choice. Each has the decision, the reason, and what it affects.

## D1 — Map directions
The map follows figure 1 of the brief with north = up and east = right: Study/Storage/Gallery on one row,
Library/Central hall/Kitchen below it, the entrance at the bottom and the exit above the gallery.

| Passage | From → To | Lock |
|---|---|---|
| entrance ↔ central_hall | entrance **north** → central_hall | — |
| central_hall ↔ library | central_hall **west** → library | — |
| central_hall ↔ kitchen | central_hall **east** → kitchen | — |
| library ↔ study | library **north** → study | — |
| kitchen ↔ gallery | kitchen **north** → gallery | `brass_key` (dashed in the figure) |
| study ↔ storage | study **east** → storage | `silver_key` (dashed in the figure) |
| storage ↔ gallery | storage **east** → gallery | — |
| gallery ↔ exit | gallery **north** → exit | — |

## D2 — Identifiers
Keys are `brass_key` and `silver_key`, as in the brief's object table, `use` rule and observation example.
Rooms are snake_case English ids (`central_hall`, …); clues are `clue_<room>`. Directions are full lowercase words.

## D3 — `use` contract
`use(object_id, target_id)`:
* pick up: `target_id` is `"inventory"` or `""`; the key must be visible (its room inspected) and not taken;
* unlock: `target_id` is a direction **or** the adjacent room id behind a locked door; the key must be held
  and must be the one that door needs. Unlocking opens the passage in both directions and keeps the key.
Clues cannot be used: `inspect` discovers them (+10 the first time).

## D4 — Observation
The four required fields (`location`, `inventory`, `objects`, `goal`) plus `exits` and `locked_exits` of
the current room. The map and its locks are public game rules, so exits leak nothing; the hidden part is
which objects lie where. `objects` lists only items of the current room that an `inspect` revealed and
that are still there (a collected key moves to `inventory`).

## D5 — Local inference: transformers in-process, fp16, no quantization (superseded by D17)
Qwen2.5-1.5B-Instruct in fp16 needs ~3.1 GB and fits the 8 GB RTX 2080 Max-Q. Turing has no native bf16,
so fp16 on CUDA, fp32 on CPU. In-process `generate` gives exact token counts (chat template included),
per-call seeding and assistant prefill. Ollama would report only uncached prompt tokens; vLLM needs a
~10 GB image and sm_80 for its fast paths. No quantization: it would add a confounder.

## D6 — API inference: AvalAI through the OpenAI SDK (superseded by D17; API runs dropped)
AvalAI is OpenAI-compatible (`https://api.avalai.ir/v1`). It does not host Qwen2.5-1.5B, so API runs use
`gpt-4o-mini` and are reported as a **supplementary** experiment. Usage numbers come from the API
response; the pre-call budget check uses a conservative estimate (len/3). Prefill is not available on
chat APIs, so JSON mode (`response_format=json_object`) is used instead.

## D7 — Both systems come from one graph builder
`build_graph(nodes, use_critic)` — the baseline only drops the `critic` node and its edge. Producer,
Validator, Fallback, Execute, prompts, budget and logging are the same objects in both systems, which is
what makes the comparison fair.

## D8 — What counts as an invalid proposal (I)
Every Producer proposal (initial or revision) the Validator rejects, structural or legal, counts once
(−5). Fallback attempts are not agent proposals: invalid ones are logged separately and not penalised.
An unparseable Critic reply is logged (`critic_parse_errors`), treated as a rejection, and not penalised.

## D9 — Execution needs `valid AND approved`
The Critic sees the Validator report and should never approve an invalid action; if it does, the action
is still not executed and the event is counted as `critic_approved_invalid` (rubber-stamping).

## D10 — Fallback is rule based (zero tokens)
Attempt 1 turns the Critic's last `suggestion` into an action (two-agent only), attempt 2 is a planner over
visible knowledge (inspect new room → take visible key → unlock a door you can open → BFS towards the exit,
a seen key, or the nearest uninspected room), attempt 3 is a safe action. Each attempt goes through the
Validator. Fallback actions are tagged `source="fallback"` in every log.

## D11 — Generation settings and seeds (settings superseded by D19; seeding unchanged)
`temperature=0.3, top_p=0.8, top_k=20, repetition_penalty=1.0` (the model card default is 1.1, which hurts
JSON), `max_new_tokens` 64 for the Producer and 128 for the Critic. The 5 pairs differ only by seed
(11…55). Each call is seeded with `hash(pair_seed, step, role, attempt)`, so in a pair both systems draw
the same random numbers for the same call (common random numbers).

## D12 — Statistics
n = 5 pairs: descriptive statistics, paired differences and win counts. The smallest two-sided Wilcoxon
p-value with n = 5 is 2/2⁵ = 0.0625, so no significance claims are made.

## D13 — GitHub repository is private
The brief neither allows nor forbids publishing; a public repository before grading would let others copy
the work, which is an academic-integrity risk for the author. It can be made public after grading.

## D14 — torch lives in a default dependency group, not an extra
With torch as an extra, a plain `uv run ...` re-syncs the environment without it. Groups `gpu` (default) and `cpu`
are declared as conflicting, each with its own PyTorch index, so `uv sync` / `uv run` keep CUDA torch installed;
`uv sync --no-group gpu --group cpu` selects CPU wheels and `--no-group gpu` gives an API-only environment.

## D15 — One prompt iteration before the official runs
A first API episode showed the Critic claiming a room was "already inspected" when it was not; the memory line
was easy to misread. Both prompts now state `Current room already inspected: yes/no` (derived from visible memory).
The change was made before any official run, and it is identical for both systems.

## D16 — Compact Critic prompt after a pilot run (Qwen2.5-1.5B; superseded by D17–D18)
The first full local run with Qwen2.5-1.5B ended all five two-agent episodes
on the 30k token budget after 12–17 actions: the Critic prompt (~650 tokens) repeated the action catalogue and the
outcome texts of past actions, so each executed action cost ~2,050 tokens against ~900 for the baseline. The Critic
now receives the map, its review rules, the observation, the memory line and the *names* of recent actions only
(~350 tokens). The Producer prompt is byte-identical, so baseline episodes reproduce exactly. Both runs are reported:
the pilot is the evidence for how much the critique cycle's token cost matters under an equal budget.

## D17 — One model for the whole project: Qwen3-4B-Instruct-2507 (Ollama, Q8_0)
The course staff allowed models up to 4B parameters and stressed that one model must be used throughout the
project. Qwen2.5-1.5B could not follow the action contract reliably and, as a Critic, either approved everything or
rejected most valid actions, so neither agent produced useful decisions. Producer and Critic of both systems now
run Qwen3-4B-Instruct-2507 — the non-thinking release of Qwen3-4B, so no tokens go to hidden reasoning. In fp16 the
model needs ~8 GB, more than the RTX 2080 Max-Q offers with a KV cache, so it runs as 8-bit GGUF (`Q8_0`, close to
lossless) on an Ollama server on the GPU. The prompt is rendered with the model's own Hugging Face chat template and
sent in `raw` mode: the assistant prefill still works and input tokens are counted exactly. Earlier result sets were
removed from the deliverables; they used a different model.

## D18 — Division of labour in the prompts
The Producer prompt holds only the rules of the game, the observation and the action format; the Critic prompt
holds explicit evaluation criteria — legality (Validator report), progress, information value of uninspected rooms,
and waste (repeat inspections, undoing the last move, walking to a door that stays locked) — and the full trail of
executed actions so it can see loops. No prompt contains a per-room instruction or a list of legal actions.

## D19 — Sampling settings are tuned on separate seeds
Starting point: Qwen's recommended non-thinking settings (temperature 0.7, top_p 0.8, top_k 20, min_p 0).
`escape-room tune` runs a grid over temperature and top_p on tuning seeds (101, 202, 303), both systems per setting,
and ranks settings by the mean reward of the two systems together, so the choice favours neither system. The
reported pairs (seeds 11–55) are never used for tuning.

## D20 — Token budget 60,000 per episode (equal for both systems)
With Qwen3-4B a two-agent action costs ~1,900 tokens (Producer ~650 + Critic ~700 input, plus revisions), so a
30k budget ends episodes around action 16 although the agents are on track. The course staff allowed raising the
token limit. Both systems get the same 60,000-token budget per episode; the brief's other limits (30 actions, one
revision, three fallback tries) are unchanged.

## D21 — Development iterations and the final evaluation protocol
Changes made on the tuning seeds (101, 202, 303) while moving to Qwen3-4B, each kept only if it helped the system
under study:
* Critic: the Validator is the authority on legality (it used to call valid pick-ups "illegal"), and the
  information criterion counts the +10 of a clue, so it no longer walks out of an uninspected gallery.
* Critic gets the same action catalogue as the Producer: without it the Critic did not know that
  `use <key> -> inventory` means "pick up".
* Fallback skips a Critic suggestion that would re-inspect an inspected room (legal but never useful).
* Producer prompt states that every reply has both keys (`{"action": "inspect"}` without parameters was the most
  common structural error in both systems).
* Tried and reverted: listing each recent turn's rejected proposals in the Producer prompt. It did not help the
  two-agent system and made the baseline repeat its rejected proposals, so it was not a neutral change.
A first evaluation on seeds 11–55 was used for this diagnosis, so the final evaluation uses ten fresh pairs (seeds
7, 17, …, 97) that were never run during development. The sampling settings are re-tuned with the final code
before that run (D19); ties are broken in favour of Qwen's recommended values.

## D22 — Distinct trajectories instead of p-values, and a strawman check
Review of the final results: sampling works (different seeds give different answers to an open question), but the
model's game decisions are so peaked that the ten baseline episodes are one identical trajectory and the ten
two-agent episodes are two. A paired test over them counts one observation ten times, so the report no longer
presents p-values; it reports distinct trajectories (final + tuning: baseline 2, one escapes; two-agent 3, all
escape) and notes that the tuning seeds were used during development. To check that the baseline does not fail only
because the strategy criteria live in the Critic's prompt, `experiments/ablation_producer_criteria.py` reruns the
baseline with those criteria added to the Producer prompt: 0/10 escapes, four distinct trajectories, all stuck in
the kitchen loop. `run_episode` takes an optional `PromptBook` for this.
