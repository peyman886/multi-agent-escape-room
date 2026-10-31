# Decision log

Short entries for every non-obvious choice. Each has the decision, the reason, and what it affects.

## D1 — The map comes from the PDF figure (exit is north of the gallery)
The markdown transcription (`MA_HW1.md`) reconstructs the map by hand and puts the exit under the
storage room. The vector drawing in `HW1.pdf` (page 3, extracted with PyMuPDF) says otherwise:
`gallery —N/S— exit`, with Study/Storage/Gallery on one row and Library/Central hall/Kitchen below it.
With north = up and east = right:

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

The research report used the markdown map (and an upside-down orientation); none of its direction
tables are reused.

## D2 — Identifiers
Keys are `brass_key` and `silver_key`: the PDF uses this form everywhere (object table, `use` rule,
observation example); `key_brass` only appears in the markdown transcription. Rooms are snake_case
English ids (`central_hall`, …); clues are `clue_<room>`. Directions are full lowercase words.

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

## D5 — Local inference: transformers in-process, fp16, no quantization
Qwen2.5-1.5B-Instruct in fp16 needs ~3.1 GB and fits the 8 GB RTX 2080 Max-Q. Turing has no native bf16,
so fp16 on CUDA, fp32 on CPU. In-process `generate` gives exact token counts (chat template included),
per-call seeding and assistant prefill. Ollama would report only uncached prompt tokens; vLLM needs a
~10 GB image and sm_80 for its fast paths. No quantization: it would add a confounder.

## D6 — API inference: AvalAI through the OpenAI SDK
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

## D11 — Generation settings and seeds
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

## D16 — Compact Critic prompt after a pilot run
The first full local run (kept in `experiments/results/qwen2.5-1.5b-local-pilot/`) ended all five two-agent episodes
on the 30k token budget after 12–17 actions: the Critic prompt (~650 tokens) repeated the action catalogue and the
outcome texts of past actions, so each executed action cost ~2,050 tokens against ~900 for the baseline. The Critic
now receives the map, its review rules, the observation, the memory line and the *names* of recent actions only
(~350 tokens). The Producer prompt is byte-identical, so baseline episodes reproduce exactly. Both runs are reported:
the pilot is the evidence for how much the critique cycle's token cost matters under an equal budget.
